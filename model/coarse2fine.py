import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Time2Vec(nn.Module):
    def __init__(self, kernel_size):
        super(Time2Vec, self).__init__()
        self.kernel_size = kernel_size
        self.weights_linear = nn.Parameter(torch.randn(1))
        self.bias_linear = nn.Parameter(torch.randn(1))
        self.weights_periodic = nn.Parameter(torch.randn(kernel_size - 1))
        self.bias_periodic = nn.Parameter(torch.randn(kernel_size - 1))

    def forward(self, t):
        # t: (batch, seq_len, 1)
        linear = self.weights_linear * t + self.bias_linear  # (batch, seq_len, 1)
        periodic = torch.sin(self.weights_periodic * t + self.bias_periodic)  # (batch, seq_len, kernel_size-1)
        return torch.cat([linear, periodic], dim=-1)  # (batch, seq_len, kernel_size)

class POIEmbedding(nn.Module):
    def __init__(self, emb_dim, freq_dim, cat_dim=None):
        super(POIEmbedding, self).__init__()
        self.latlon_proj = nn.Linear(2, emb_dim)
        self.freq_proj = nn.Linear(freq_dim, emb_dim)
        self.cat_emb = nn.Embedding(cat_dim, emb_dim) if cat_dim is not None else None
        self.fusion = nn.Sequential(
            nn.Linear(emb_dim * (2 + (1 if cat_dim is not None else 0)), emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim)
        )

    def forward(self, latlon, freq, cat=None):
        # latlon: (num_poi, 2), freq: (num_poi, freq_dim), cat: (num_poi,) or None
        latlon_feat = self.latlon_proj(latlon)
        freq_feat = self.freq_proj(freq)
        feats = [latlon_feat, freq_feat]
        if self.cat_emb is not None and cat is not None:
            cat_feat = self.cat_emb(cat)
            feats.append(cat_feat)
        x = torch.cat(feats, dim=-1)
        return self.fusion(x)

class SpatialSoftAssignment(nn.Module):
    def __init__(self, poi_locs, temp=0.1):
        super(SpatialSoftAssignment, self).__init__()
        self.register_buffer('poi_locs', poi_locs)  # (num_poi, 2)
        self.temp = temp

    def forward(self, gps):
        # gps: (batch, seq_len, 2)
        # Compute distance to each POI
        gps_exp = gps.unsqueeze(2)  # (batch, seq_len, 1, 2)
        poi_exp = self.poi_locs.unsqueeze(0).unsqueeze(0)  # (1, 1, num_poi, 2)
        dists = torch.norm(gps_exp - poi_exp, dim=-1)  # (batch, seq_len, num_poi)
        # Softmax over POIs
        attn = F.softmax(-dists / self.temp, dim=-1)  # (batch, seq_len, num_poi)
        return attn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        """
        Implements positional encoding for transformer models.

        Args:
            d_model: Dimension of the model
            dropout: Dropout rate
            max_len: Maximum sequence length
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # Apply sine to even indices and cosine to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add batch dimension and store as buffer (not a parameter)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Add positional encoding to input tensor.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Output tensor with positional encoding added
        """
        # Add positional encoding to input (only consider sequence length of input)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class Coarse2FineNet(nn.Module):
    """
    Coarse2FineNet: A sequence-to-sequence model for generating fine-grained check-in sequences from coarse trajectory data.

    This model integrates an encoder-decoder architecture where:
    1. The Encoder processes coarse-grained trajectories (GPS coordinates, timestamps)
    2. The Decoder generates fine-grained check-in sequences as a temporal point process

    POI embeddings are shared between encoder and decoder for consistency.
    """

    def __init__(self, config, poi_locs, poi_freq, poi_cat=None):
        """
        Initialize the Coarse2FineNet model.

        Args:
            config: Configuration object with hierarchical model hyperparameters
            poi_locs: Tensor of POI locations (num_poi, 2)
            poi_freq: Tensor of POI visit frequencies (num_poi, freq_dim)
            poi_cat: Optional tensor of POI categories (num_poi,)
        """
        super(Coarse2FineNet, self).__init__()

        # Store POI attributes as buffers to avoid gradient retention
        self.register_buffer('poi_locs', poi_locs)
        self.register_buffer('poi_freq', poi_freq)
        if poi_cat is not None:
            self.register_buffer('poi_cat', poi_cat)
        else:
            self.poi_cat = None
        self.num_poi = poi_locs.shape[0]

        # Create shared POI embeddings
        freq_dim = poi_freq.size(1)
        cat_dim = int(poi_cat.max().item()) + 1 if poi_cat is not None else None
        self.poi_embedding = POIEmbedding(config.s2_model.enc_hidden_dim, freq_dim, cat_dim)

        # Initialize POI embedding table as None - will be computed after model is moved to device
        self.poi_emb_table = None
        
        # Initialize encoder and decoder as None - will be created after device transfer
        self.encoder = None
        self.decoder = None

        # Store config for later use
        self.config = config
        self.min_interval = config.s2_model.min_interval  # In minutes, as per config
        self.coarse_interval = config.s2_model.coarse_interval  # In minutes, as per config
        
        # Convert to normalized time if needed (will be set in _detect_time_scale)
        self.adaptive_min_interval = None
        self.adaptive_coarse_interval = None

    def _compute_poi_embedding_table(self):
        """Compute POI embedding table after model is moved to device"""
        if self.poi_emb_table is None:
            with torch.no_grad():
                if self.poi_cat is not None:
                    poi_emb_table = self.poi_embedding(self.poi_locs, self.poi_freq, self.poi_cat)
                else:
                    poi_emb_table = self.poi_embedding(self.poi_locs, self.poi_freq)
                
                # Set the embedding table directly since it's already defined
                self.poi_emb_table = poi_emb_table
                
                # Initialize encoder and decoder now that we have the embedding table
                self.encoder = EncoderModule(self.config, self.poi_locs, self.poi_freq, self.poi_emb_table)
                self.decoder = DecoderModule(self.config, self.poi_locs, self.num_poi, self.poi_emb_table)
                
                # Get the current device of the model and move encoder/decoder to the same device
                device = next(self.parameters()).device
                self.encoder = self.encoder.to(device)
                self.decoder = self.decoder.to(device)

    def _detect_time_scale(self, timestamps):
        """
        Detect if timestamps are normalized (0-1) or in absolute time (minutes)
        and adjust intervals accordingly.
        """
        max_time = timestamps.max().item()
        min_time = timestamps.min().item()
        
        # If timestamps are in 0-1 range, they're normalized
        if max_time <= 1.0 and min_time >= 0.0:
            # Convert minute-based config values to normalized time scale
            # Assuming duration from config (total trajectory duration in minutes)
            total_duration_minutes = self.config.data.duration  # e.g., 10080 minutes = 7 days
            
            # Convert intervals from minutes to normalized (0-1) scale
            self.adaptive_min_interval = self.min_interval / total_duration_minutes
            self.adaptive_coarse_interval = self.coarse_interval / total_duration_minutes
            
            return True
        else:
            # Use configured intervals directly for absolute time (assume in minutes)
            self.adaptive_min_interval = self.min_interval
            self.adaptive_coarse_interval = self.coarse_interval
            return False

    def forward(self, gps, t_coarse, target_pois=None, target_times=None, coarse_lengths=None, target_lengths=None):
        """
        Forward pass through the Coarse2FineNet model.

        Args:
            gps: GPS coordinates (batch, seq_len, 2)
            t_coarse: Coarse timestamps (batch, seq_len, 1)
            target_pois: Optional target POI indices for teacher forcing (batch, tgt_seq_len)
            target_times: Optional target timestamps for teacher forcing (batch, tgt_seq_len, 1)
            coarse_lengths: Optional lengths of each coarse trajectory in the batch (batch,)
            target_lengths: Optional lengths of each fine-grained trajectory in the batch (batch,)

        Returns:
            poi_logits: POI prediction logits (batch, tgt_seq_len, num_poi)
            time_preds: Predicted timestamps (batch, tgt_seq_len, 1)
            mask: Valid sequence mask (batch, tgt_seq_len)
            encoder_outputs: Encoder hidden states (batch, seq_len, hidden_dim)
        """
        # Ensure POI embedding table is computed (lazy initialization after device transfer)
        if self.poi_emb_table is None:
            self._compute_poi_embedding_table()
            
        # Encode coarse-grained trajectory with length information
        encoder_outputs, encoder_hidden, encoder_padding_mask = self.encoder(gps, t_coarse, coarse_lengths)

        # Detect time scale and adjust intervals
        is_normalized = self._detect_time_scale(t_coarse)

        # Decode to generate fine-grained check-ins
        poi_logits, time_preds, mask = self.decoder(
            encoder_outputs,
            t_coarse,
            target_pois=target_pois,
            target_times=target_times,
            target_lengths=target_lengths,
            encoder_padding_mask=encoder_padding_mask,
            adaptive_min_interval=self.adaptive_min_interval,
            adaptive_coarse_interval=self.adaptive_coarse_interval
        )

        return poi_logits, time_preds, mask, encoder_outputs

    def inference(self, gps, t_coarse, coarse_lengths=None, temperature=1.0):
        """
        Generate fine-grained check-in sequences from coarse-grained inputs.

        Args:
            gps: GPS coordinates (batch, seq_len, 2)
            t_coarse: Coarse timestamps (batch, seq_len, 1)
            coarse_lengths: Optional lengths of each coarse trajectory in the batch (batch,)
            temperature: Temperature for controlling diversity in POI sampling

        Returns:
            all_pois: List of POI sequences for each batch item
            all_times: List of fine timestamp sequences for each batch item
        """
        # Ensure POI embedding table is computed (lazy initialization after device transfer)
        if self.poi_emb_table is None:
            self._compute_poi_embedding_table()
            
        # Encode coarse-grained trajectory with length information
        encoder_outputs, _, encoder_padding_mask = self.encoder(gps, t_coarse, coarse_lengths)

        # Detect time scale and adjust intervals
        is_normalized = self._detect_time_scale(t_coarse)

        # Generate fine-grained check-ins
        all_pois, all_times = self.decoder.inference(
            encoder_outputs,
            t_coarse,
            encoder_padding_mask=encoder_padding_mask,
            temperature=temperature,
            adaptive_min_interval=self.adaptive_min_interval,
            adaptive_coarse_interval=self.adaptive_coarse_interval
        )

        return all_pois, all_times

    def compute_loss(self, poi_logits, time_preds, target_pois, target_times, mask):
        """
        Compute the combined loss for training with enhanced spatial metrics.

        Args:
            poi_logits: POI prediction logits (batch, seq_len, num_poi)
            time_preds: Predicted timestamps (batch, seq_len, 1)
            target_pois: Ground truth POI indices (batch, seq_len)
            target_times: Ground truth timestamps (batch, seq_len, 1)
            mask: Valid sequence mask (batch, seq_len)

        Returns:
            total_loss: Combined loss for training
            poi_loss: POI prediction loss component
            time_loss: Timestamp prediction loss component
            spatial_loss: Spatial distance loss component
        """
        # Calculate POI classification loss (WHERE)
        poi_loss = F.cross_entropy(
            poi_logits.view(-1, self.num_poi),
            target_pois.view(-1),
            reduction='none'
        ).view_as(target_pois)

        # Apply mask and average
        poi_loss = (poi_loss * mask).sum() / mask.sum().clamp(min=1)

        # Calculate time prediction loss (WHEN)
        time_diff = torch.abs(time_preds - target_times)
        time_loss = time_diff.squeeze(-1)

        # Apply mask and average
        time_loss = (time_loss * mask).sum() / mask.sum().clamp(min=1)

        # Calculate spatial distance loss (using registered buffers to avoid retention)
        # Since poi_locs is now a buffer, it won't maintain gradients across batches
        batch_size, seq_len = target_pois.shape
        device = target_pois.device

        # Get predicted POIs
        pred_pois = torch.argmax(poi_logits, dim=-1)  # (batch, seq_len)

        # Get locations for predicted and target POIs (poi_locs is now a buffer)
        pred_locs = self.poi_locs[pred_pois]  # (batch, seq_len, 2)
        target_locs = self.poi_locs[target_pois]  # (batch, seq_len, 2)
        
        # Calculate euclidean distance
        spatial_distances = torch.norm(pred_locs - target_locs, p=2, dim=-1)  # (batch, seq_len)
        
        # Apply mask and average
        spatial_loss = (spatial_distances * mask).sum() / mask.sum().clamp(min=1)

        # Return combined loss and individual components
        spatial_weight = self.config.s2_model.spatial_loss_weight
        time_weight = self.config.s2_model.time_loss_weight
        poi_weight = self.config.s2_model.poi_loss_weight

        total_loss = poi_loss * poi_weight + time_weight * time_loss + spatial_weight * spatial_loss
        return total_loss, poi_loss, time_loss, spatial_loss

class EncoderModule(nn.Module):
    """
    Encoder module for processing coarse-grained trajectories.
    A simplified version that uses pre-computed POI embeddings.
    """

    def __init__(self, config, poi_locs, poi_freq, poi_emb_table):
        super(EncoderModule, self).__init__()
        self.time2vec = Time2Vec(config.s2_model.time2vec_dim)
        self.spatial_assign = SpatialSoftAssignment(poi_locs, temp=config.s2_model.spatial_temp)
        self.input_proj = nn.Linear(2 + config.s2_model.time2vec_dim, config.s2_model.enc_hidden_dim)

        # Store POI embedding table
        self.poi_emb_table = poi_emb_table

        # Add a projection layer for POI embedding if needed
        self.poi_emb_proj = None
        if self.poi_emb_table.shape[-1] != config.s2_model.enc_hidden_dim:
            self.poi_emb_proj = nn.Linear(self.poi_emb_table.shape[-1], config.s2_model.enc_hidden_dim)

        # Transformer encoder
        hidden_dim = config.s2_model.enc_hidden_dim
        num_layers = config.s2_model.transformer_layers
        num_heads = config.s2_model.num_heads
        dropout = config.s2_model.transformer_dropout

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=config.s2_model.dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Position encoding for transformer
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)

        # Store POI frequency table for temporal attention
        self.poi_freq = poi_freq  # (num_poi, freq_dim)

        # Temporal attention projection
        freq_dim = poi_freq.size(1)
        self.temporal_proj = nn.Sequential(
            nn.Linear(config.s2_model.time2vec_dim, freq_dim),
            nn.Softmax(dim=-1)
        )

        # Dynamic fusion network (context-dependent approach)
        self.dynamic_fusion_net = nn.Sequential(
            nn.Linear(config.s2_model.enc_hidden_dim + config.s2_model.time2vec_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, gps, t, lengths=None):
        """
        Encode trajectories with spatial and temporal attention.

        Args:
            gps: GPS coordinates, shape (batch, seq_len, 2)
            t: Timestamps, shape (batch, seq_len, 1)
            lengths: Optional sequence lengths for variable-length sequences in a batch
                    If None, all sequences are assumed to have the same length

        Returns:
            out: Encoded trajectory features, shape (batch, seq_len, enc_hidden_dim)
            h: Final hidden state (context vector), shape (1, batch, enc_hidden_dim)
            padding_mask: Mask for padding positions (1 = padding, 0 = valid)
        """
        batch_size, seq_len = gps.shape[0], gps.shape[1]
        device = gps.device

        # Create padding mask if lengths are provided
        padding_mask = None
        if lengths is not None:
            padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
            for i, length in enumerate(lengths):
                padding_mask[i, length:] = True  # Mark padding positions

        # 1. Feature extraction and projection
        tvec = self.time2vec(t)  # (batch, seq_len, time2vec_dim)
        x = torch.cat([gps, tvec], dim=-1)  # (batch, seq_len, 2+time2vec_dim)
        x = self.input_proj(x)  # (batch, seq_len, enc_hidden_dim)

        # 2. Spatial attention computation
        spatial_attn = self.spatial_assign(gps)  # (batch, seq_len, num_poi)

        # 3. Temporal attention computation
        # 3.1 Project time embedding to match frequency dimension space
        time_weights = self.temporal_proj(tvec)  # (batch, seq_len, freq_dim)

        # 3.2 Prepare tensors for broadcasting
        expanded_poi_freq = self.poi_freq.unsqueeze(0).unsqueeze(0)  # (1, 1, num_poi, freq_dim)
        expanded_time_weights = time_weights.unsqueeze(2)  # (batch, seq_len, 1, freq_dim)

        # 3.3 Calculate time-specific popularity score for each POI
        poi_temporal_scores = torch.sum(expanded_poi_freq * expanded_time_weights, dim=-1)  # (batch, seq_len, num_poi)
        temporal_attn = F.softmax(poi_temporal_scores, dim=-1)  # Normalize to get attention distribution

        # Apply padding mask to attention distributions if provided
        if padding_mask is not None:
            mask_expanded = padding_mask.unsqueeze(-1).expand_as(spatial_attn)
            spatial_attn = spatial_attn.masked_fill(mask_expanded, 0)
            temporal_attn = temporal_attn.masked_fill(mask_expanded, 0)

            # Re-normalize the attention distributions
            spatial_norm = spatial_attn.sum(dim=-1, keepdim=True).clamp(min=1e-10)
            temporal_norm = temporal_attn.sum(dim=-1, keepdim=True).clamp(min=1e-10)
            spatial_attn = spatial_attn / spatial_norm
            temporal_attn = temporal_attn / temporal_norm

        # 4. Dynamic context-aware fusion of spatial and temporal attention
        # 4.1 Compute trajectory-level context vectors (using only valid portions with mask)
        if padding_mask is not None:
            # Create a mask for valid positions
            valid_mask = (~padding_mask).float().unsqueeze(-1)  # (batch, seq_len, 1)

            # Compute weighted average for contexts
            x_sum = (x * valid_mask).sum(dim=1)  # (batch, enc_hidden_dim)
            t_sum = (tvec * valid_mask).sum(dim=1)  # (batch, time2vec_dim)

            # Normalize by the number of valid positions
            valid_count = valid_mask.sum(dim=1)  # (batch, 1)
            x_context = (x_sum / valid_count).unsqueeze(1)  # (batch, 1, enc_hidden_dim)
            t_context = (t_sum / valid_count).unsqueeze(1)  # (batch, 1, time2vec_dim)
        else:
            x_context = torch.mean(x, dim=1, keepdim=True)  # (batch, 1, enc_hidden_dim)
            t_context = torch.mean(tvec, dim=1, keepdim=True)  # (batch, 1, time2vec_dim)

        fusion_context = torch.cat([x_context, t_context], dim=-1)  # (batch, 1, enc_hidden_dim+time2vec_dim)

        # 4.2 Generate trajectory-specific fusion weights based on context
        dynamic_weights = self.dynamic_fusion_net(fusion_context)  # (batch, 1, 2)

        # 4.3 Extract individual weights and ensure proper broadcasting dimensions
        spatial_weight = dynamic_weights[:, :, 0].unsqueeze(-1)  # (batch, 1, 1)
        temporal_weight = dynamic_weights[:, :, 1].unsqueeze(-1)  # (batch, 1, 1)

        # 4.4 Compute weighted combination of spatial and temporal attention
        fused_attn = spatial_weight * spatial_attn + temporal_weight * temporal_attn  # (batch, seq_len, num_poi)

        # 5. Apply fused attention to POI embeddings
        poi_emb = torch.matmul(fused_attn, self.poi_emb_table)  # (batch, seq_len, poi_emb_dim)

        # 6. Projection if dimensions don't match
        if self.poi_emb_proj is not None:
            poi_emb = self.poi_emb_proj(poi_emb)  # (batch, seq_len, enc_hidden_dim)

        # 7. Combine projected features with POI-weighted embeddings
        x = x + poi_emb  # Feature fusion: (batch, seq_len, enc_hidden_dim)

        # 8. Apply positional encoding for transformer
        x = self.pos_encoder(x)

        # 9. Apply transformer encoder with padding mask
        src_key_padding_mask = padding_mask if padding_mask is not None else None
        out = self.transformer_encoder(
            x,
            src_key_padding_mask=src_key_padding_mask
        )  # (batch, seq_len, enc_hidden_dim)

        # 10. Create a context vector by averaging the valid portions of the sequence
        if padding_mask is not None:
            # Create a mask for valid positions
            valid_mask = (~padding_mask).float().unsqueeze(-1)  # (batch, seq_len, 1)

            # Compute weighted sum and normalize by valid count
            out_sum = (out * valid_mask).sum(dim=1)  # (batch, enc_hidden_dim)
            valid_count = valid_mask.sum(dim=1)  # (batch, 1)
            h = (out_sum / valid_count).unsqueeze(0)  # (1, batch, enc_hidden_dim)
        else:
            h = torch.mean(out, dim=1).unsqueeze(0)  # (1, batch, enc_hidden_dim)

        return out, h, padding_mask

class DecoderModule(nn.Module):
    """
    Temporal Point Process Decoder for generating fine-grained check-in sequences.

    A simplified version that uses pre-computed POI embeddings.
    """

    def __init__(self, config, poi_locs, num_poi, poi_emb_table):
        """
        Args:
            config: Configuration dictionary with hierarchical model hyperparameters
            poi_locs: POI locations tensor (num_poi, 2)
            num_poi: Number of POIs
            poi_emb_table: Pre-computed POI embeddings from shared embedding layer
        """
        super(DecoderModule, self).__init__()
        self.hidden_dim = config.s2_model.dec_hidden_dim
        self.num_poi = num_poi
        self.register_buffer('poi_locs', poi_locs)
        self.min_interval = config.s2_model.min_interval  # In minutes, as per config
        self.coarse_interval = config.s2_model.coarse_interval  # In minutes, as per config
        self.max_events = config.s2_model.max_events_per_interval
        self.max_seq_len = config.s2_model.max_seq_len
        self.config = config  # Store config for time scale conversion

        # Store POI embeddings
        self.poi_emb_table = poi_emb_table

        # Projection if dimensions don't match
        enc_poi_dim = poi_emb_table.shape[1]
        if enc_poi_dim != self.hidden_dim:
            self.poi_proj = nn.Linear(enc_poi_dim, self.hidden_dim)
        else:
            self.poi_proj = nn.Identity()

        # Time embedding
        self.time_embedding = Time2Vec(self.hidden_dim)

        # Position encoding for transformer
        self.pos_encoder = PositionalEncoding(self.hidden_dim, dropout=config.s2_model.dropout)

        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim,
            nhead=config.s2_model.num_heads,
            dim_feedforward=config.s2_model.dim_feedforward,
            dropout=config.s2_model.dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config.s2_model.decoder_layers
        )

        # Point Process Components

        # 1. WHERE: POI prediction
        self.poi_projection = nn.Linear(self.hidden_dim, num_poi)

        # 2. WHEN: Conditional intensity function for timing
        self.intensity_net = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 2, 1),
            nn.Softplus()  # Ensure positive intensity
        )

        # Tokens and embeddings
        self.start_token = nn.Parameter(torch.randn(1, 1, self.hidden_dim))
        self.eos_token = nn.Parameter(torch.randn(1, 1, self.hidden_dim))
        self.interval_embedding = nn.Linear(2, self.hidden_dim)

    def get_poi_embedding(self, poi_indices):
        """Get POI embeddings from the shared embedding table"""
        return self.poi_proj(F.embedding(poi_indices, self.poi_emb_table))

    def create_causal_mask(self, seq_len):
        """Create causal mask for transformer decoder"""
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        return mask

    def forward(self, enc_out, t_coarse, target_pois=None, target_times=None, target_lengths=None, 
                encoder_padding_mask=None, adaptive_min_interval=None, adaptive_coarse_interval=None):
        """
        Forward pass to generate fine-grained check-ins from coarse intervals

        Args:
            enc_out: Encoder output states (batch, seq_len_coarse, hidden_dim)
            t_coarse: Coarse timestamps (batch, seq_len_coarse, 1)
            target_pois: Target POI indices for teacher forcing (batch, max_seq_len)
            target_times: Target timestamps for teacher forcing (batch, max_seq_len, 1)
            target_lengths: Optional lengths of target sequences for each batch item (batch,)
            encoder_padding_mask: Optional mask for encoder outputs (batch, seq_len_coarse)

        Returns:
            poi_logits: POI logits for the entire sequence (batch, seq_len, num_poi)
            time_preds: Predicted timestamps for the entire sequence (batch, seq_len, 1)
            mask: Valid mask for the sequence (batch, seq_len)
        """
        batch_size = enc_out.shape[0]
        device = enc_out.device

        # Use adaptive intervals if provided, otherwise use defaults
        min_interval = adaptive_min_interval if adaptive_min_interval is not None else self.min_interval
        coarse_interval = adaptive_coarse_interval if adaptive_coarse_interval is not None else self.coarse_interval

        # Create valid coarse timestamps mask if encoder padding mask is provided
        valid_coarse_mask = None
        if encoder_padding_mask is not None:
            valid_coarse_mask = ~encoder_padding_mask

        # Prepare coarse interval information (only use valid intervals)
        t_end = t_coarse + coarse_interval
        interval_info = torch.cat([t_coarse, t_end], dim=-1)  # (batch, seq_len_coarse, 2)
        interval_embeddings = self.interval_embedding(interval_info)  # (batch, seq_len_coarse, hidden_dim)

        # Add interval information to encoder output
        memory = enc_out + interval_embeddings  # (batch, seq_len_coarse, hidden_dim)

        if self.training and target_pois is not None and target_times is not None:
            # Training mode with teacher forcing
            seq_len = target_pois.size(1)

            # Create mask for valid target positions (during training)
            if target_lengths is not None:
                target_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
                for b, length in enumerate(target_lengths):
                    target_mask[b, length:] = True

                # Use this mask to create a valid sequence mask
                mask = (~target_mask).float()
            else:
                # If no target lengths provided, assume all positions are valid
                mask = torch.ones(batch_size, seq_len, device=device)

            # Embed target POIs using shared embeddings
            poi_embeds = self.get_poi_embedding(target_pois)

            # Embed target times
            time_embeds = self.time_embedding(target_times)

            # Combine embeddings
            tgt_embeds = poi_embeds + time_embeds

            # Apply positional encoding
            tgt_embeds = self.pos_encoder(tgt_embeds)

            # Create causal mask for autoregressive generation
            tgt_mask = self.create_causal_mask(seq_len).to(device)

            # Create memory key padding mask for transformer decoder if encoder padding mask is provided
            memory_key_padding_mask = encoder_padding_mask if encoder_padding_mask is not None else None

            # Apply transformer decoder with both masks
            decoder_output = self.transformer_decoder(
                tgt=tgt_embeds,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=memory_key_padding_mask
            )

            # 1. WHERE: Predict POIs
            poi_logits = self.poi_projection(decoder_output)

            # 2. WHEN: Predict timing using the conditional intensity function
            intensity = self.intensity_net(decoder_output)  # (batch, seq_len, 1)

            # Convert to time increments using mean of exponential distribution (1/λ)
            time_increments = 1.0 / (intensity + 1e-10)  # Avoid division by zero

            # Constrain increments (min and max values)
            min_dt = min_interval
            max_dt = coarse_interval * 0.5  # Conservative max increment
            time_increments = torch.clamp(time_increments, min=min_dt, max=max_dt)

            # Convert time increments to absolute timestamps with monotonic guarantee
            time_preds = torch.zeros_like(time_increments)
            time_preds[:, 0, :] = t_coarse[:, 0, :]  # Start with first coarse timestamp

            for i in range(1, seq_len):
                # Ensure increment is always positive and at least min_dt
                increment = time_increments[:, i-1, :]  # This is already clamped above
                time_preds[:, i, :] = time_preds[:, i-1, :] + increment

            # Apply mask to time predictions to zero out invalid positions
            time_preds = time_preds * mask.unsqueeze(-1)

        else:
            # Inference mode - generate autoregressively using the point process
            max_seq_len = self.max_seq_len

            # Initialize outputs
            poi_logits = torch.zeros(batch_size, max_seq_len, self.num_poi, device=device)
            time_preds = torch.zeros(batch_size, max_seq_len, 1, device=device)
            mask = torch.zeros(batch_size, max_seq_len, device=device)

            # Start with initial token
            decoder_input = self.start_token.expand(batch_size, 1, -1)

            # Set initial timestamp to first coarse interval start
            curr_time = t_coarse[:, 0, :].clone()
            time_preds[:, 0, :] = curr_time

            # Track which intervals each sample is currently in
            curr_interval_idx = torch.zeros(batch_size, dtype=torch.long, device=device)

            # Track whether each sample has finished generation
            is_finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

            # For samples with empty encoder input (all padding), mark as finished immediately
            if encoder_padding_mask is not None:
                for b in range(batch_size):
                    if encoder_padding_mask[b].all():
                        is_finished[b] = True

            # Create memory key padding mask for transformer decoder if encoder padding mask is provided
            memory_key_padding_mask = encoder_padding_mask if encoder_padding_mask is not None else None

            # Generate sequence
            for i in range(max_seq_len):
                # Apply positional encoding
                pos_input = self.pos_encoder(decoder_input)

                # Apply transformer decoder
                decoder_output = self.transformer_decoder(
                    tgt=pos_input,
                    memory=memory,
                    memory_key_padding_mask=memory_key_padding_mask
                )

                # Get predictions for current step
                current_output = decoder_output[:, -1].unsqueeze(1)  # (batch, 1, hidden_dim)

                # 1. WHERE: Predict POI
                current_poi_logits = self.poi_projection(current_output)  # (batch, 1, num_poi)
                poi_logits[:, i, :] = current_poi_logits.squeeze(1)

                # Sample POI
                poi_probs = F.softmax(current_poi_logits, dim=-1)
                sampled_poi = torch.multinomial(poi_probs.view(batch_size, -1), 1)  # (batch, 1)

                # 2. WHEN: Predict time using conditional intensity
                current_intensity = self.intensity_net(current_output)  # (batch, 1, 1)

                # Sample inter-arrival time from exponential distribution
                if i > 0:
                    random_sample = torch.rand_like(current_intensity)
                    dt = -torch.log(random_sample) / (current_intensity + 1e-10)
                    dt = torch.clamp(dt, min=min_interval, max=coarse_interval)

                    # Add time increment to previous time (ensure monotonicity)
                    new_time = curr_time + dt.squeeze(-1)

                    # Check if we've exceeded interval boundary for each batch item
                    for b in range(batch_size):
                        if not is_finished[b]:
                            # Determine valid coarse sequence length for this batch item
                            coarse_len = t_coarse.size(1)
                            if valid_coarse_mask is not None:
                                coarse_len = valid_coarse_mask[b].sum().item()

                            # Get end time of current interval
                            curr_end = t_end[b, curr_interval_idx[b], 0]

                            if new_time[b, 0] >= curr_end - min_interval:
                                # Move to next interval if available
                                if curr_interval_idx[b] < coarse_len - 1:
                                    curr_interval_idx[b] += 1
                                    # Ensure monotonicity: start at max(next_interval_start, current_time + min_interval)
                                    next_start = t_coarse[b, curr_interval_idx[b], 0]
                                    new_time[b, 0] = torch.max(next_start, curr_time[b, 0] + min_interval)
                                else:
                                    # No more intervals, mark as finished
                                    is_finished[b] = True
                                    # Clamp to end boundary but maintain monotonicity
                                    new_time[b, 0] = torch.min(new_time[b, 0], curr_end)
                                    new_time[b, 0] = torch.max(new_time[b, 0], curr_time[b, 0] + min_interval)
                            else:
                                # Always ensure monotonicity (never go backwards)
                                new_time[b, 0] = torch.max(new_time[b, 0], curr_time[b, 0] + min_interval)
                    
                    # Update current time
                    curr_time = new_time

                # Store current time prediction
                time_preds[:, i, :] = curr_time

                # Update mask for valid entries
                mask[:, i] = ~is_finished

                # Stop if all sequences are finished
                if is_finished.all():
                    break

                # Prepare input for next step
                poi_embedding = self.get_poi_embedding(sampled_poi).view(batch_size, 1, -1)
                time_embedding = self.time_embedding(curr_time.unsqueeze(-1))
                next_input = poi_embedding + time_embedding

                # Update decoder input
                decoder_input = torch.cat([decoder_input, next_input], dim=1)

        return poi_logits, time_preds, mask

    def inference(self, enc_out, t_coarse, encoder_padding_mask=None, temperature=1.0, 
                  adaptive_min_interval=None, adaptive_coarse_interval=None):
        """
        Generate fine-grained trajectories during inference using the point process.

        Args:
            enc_out: Encoder outputs (batch, seq_len_coarse, hidden_dim)
            t_coarse: Coarse timestamps (batch, seq_len_coarse, 1)
            encoder_padding_mask: Optional mask for encoder outputs (batch, seq_len_coarse)
            temperature: Temperature for POI sampling (higher = more diversity)

        Returns:
            all_pois: List of generated POI indices per batch
            all_times: List of fine-grained timestamps per batch
        """
        batch_size = enc_out.size(0)
        device = enc_out.device

        # Run forward pass in inference mode
        poi_logits, time_preds, mask = self.forward(
            enc_out,
            t_coarse,
            encoder_padding_mask=encoder_padding_mask,
            adaptive_min_interval=adaptive_min_interval,
            adaptive_coarse_interval=adaptive_coarse_interval
        )

        # Convert to lists of POIs and times for each batch
        all_pois = []
        all_times = []

        for b in range(batch_size):
            # Get valid sequence length for this batch
            valid_len = mask[b].sum().int().item()

            if valid_len > 0:
                # Apply temperature to logits
                scaled_logits = poi_logits[b, :valid_len] / temperature

                # Sample POIs from logits
                poi_probs = F.softmax(scaled_logits, dim=-1)
                sampled_pois = torch.multinomial(poi_probs, 1).squeeze(-1).tolist()

                # Get times for valid sequence
                batch_times = time_preds[b, :valid_len].squeeze(-1).tolist()

                all_pois.append(sampled_pois)
                all_times.append(batch_times)
            else:
                # Handle case with no valid outputs
                all_pois.append([])
                all_times.append([])

        return all_pois, all_times

def test_coarse2fine():
    import torch
    import numpy as np

    print("\n" + "="*50)
    print("Testing Coarse2FineNet - Integrated Encoder-Decoder Architecture")
    print("="*50)

    # Test configuration
    batch = 4  # Increased batch size to test variable lengths
    seq_len_coarse = 6
    num_poi = 15
    enc_hidden_dim = 32
    dec_hidden_dim = 32
    freq_dim = 8
    cat_dim = 4
    time2vec_dim = 8

    # Create test POI locations in a grid pattern for better visualization
    poi_locs = torch.zeros(num_poi, 2)
    for i in range(num_poi):
        poi_locs[i, 0] = (i % 5) * 0.2  # x coordinate
        poi_locs[i, 1] = (i // 5) * 0.2  # y coordinate

    # Create structured frequency data for POIs
    poi_freq = torch.zeros(num_poi, freq_dim)
    for i in range(num_poi):
        # Create peaks at different times for different POIs
        peak_time = i % freq_dim
        poi_freq[i, peak_time] = 0.6
        poi_freq[i, (peak_time + 1) % freq_dim] = 0.3
        poi_freq[i, (peak_time + 2) % freq_dim] = 0.1

    # Create POI categories
    poi_cat = torch.randint(0, cat_dim, (num_poi,))

    # Create structured coarse timestamps (every 2 hours)
    t_coarse = torch.tensor([0.0, 2.0, 6.0, 10.0, 18.0, 20.0]).unsqueeze(0).repeat(batch, 1).unsqueeze(-1)

    # Create GPS locations near different POIs
    gps = poi_locs[torch.randint(0, num_poi, (batch, seq_len_coarse))].clone()
    # Add small noise to GPS
    gps += 0.05 * torch.randn_like(gps)

    config = {
        's2_model': {
            'time2vec_dim': time2vec_dim,
            'enc_hidden_dim': enc_hidden_dim,
            'dec_hidden_dim': dec_hidden_dim,
            'spatial_temp': 0.1,
            'time_unit': 1.0,
            'coarse_interval': 2.0,
            'max_events_per_interval': 10,
            'max_seq_len': 50,
            'time_loss_weight': 0.5,
            'spatial_loss_weight': 0.5,
            'min_interval': 1/60,  # 1 minute
            # Transformer specific parameters
            'transformer_layers': 2,
            'decoder_layers': 2,
            'num_heads': 4,
            'dropout': 0.1,
            'transformer_dropout': 0.1,
            'dim_feedforward': enc_hidden_dim * 4
        }
    }

    # Initialize the Coarse2FineNet
    model = Coarse2FineNet(config, poi_locs, poi_freq, poi_cat)

    # Print model architecture summary
    print(f"\nCoarse2FineNet Architecture:")
    print(f"- Shared POI Embedding: {model.poi_emb_table.shape}")
    print(f"- Encoder Hidden Dim: {config['s2_model']['enc_hidden_dim']}")
    print(f"- Decoder Hidden Dim: {config['s2_model']['dec_hidden_dim']}")
    print(f"- Time2Vec Dim: {config['s2_model']['time2vec_dim']}")

    # ------------------------------------------------------------
    # Test 1: Basic forward pass with identical sequence lengths
    # ------------------------------------------------------------
    print("\nTest 1: Basic forward pass (identical sequence lengths)...")
    target_seq_len = 20
    target_pois = torch.randint(0, num_poi, (batch, target_seq_len))
    target_times = torch.sort(torch.rand(batch, target_seq_len, 1) * 10, dim=1)[0]

    poi_logits, time_preds, mask, encoder_outputs = model(gps, t_coarse, target_pois, target_times)

    print(f"POI logits shape: {poi_logits.shape}")
    print(f"Time predictions shape: {time_preds.shape}")
    print(f"Encoder outputs shape: {encoder_outputs.shape}")

    # Test loss computation
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    total_loss, poi_loss, time_loss, spatial_loss = model.compute_loss(poi_logits, time_preds, target_pois, target_times, mask)
    print(f"Total Loss: {total_loss.item():.4f}")
    print(f"POI Loss: {poi_loss.item():.4f}")
    print(f"Time Loss: {time_loss.item():.4f}")
    print(f"Spatial Loss: {spatial_loss.item():.4f}")

    # test backpropagation
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    print("✓ Basic forward pass and loss computation successful!")

    total_loss, poi_loss, time_loss, spatial_loss = model.compute_loss(poi_logits, time_preds, target_pois, target_times, mask)
    print(f"Total Loss: {total_loss.item():.4f}")
    print(f"POI Loss: {poi_loss.item():.4f}")
    print(f"Time Loss: {time_loss.item():.4f}")
    print(f"Spatial Loss: {spatial_loss.item():.4f}")

    # test backpropagation
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    print("✓ Basic forward pass and loss computation successful!")



    # ------------------------------------------------------------
    # Test 2: Variable-length coarse sequences
    # ------------------------------------------------------------
    print("\nTest 2: Variable-length coarse sequences...")
    # Create variable-length coarse trajectories
    coarse_lengths = torch.tensor([6, 5, 4, 3])  # Different lengths for each batch item

    # Create target sequences
    target_seq_len = 15
    target_pois = torch.randint(0, num_poi, (batch, target_seq_len))
    target_times = torch.sort(torch.rand(batch, target_seq_len, 1) * 10, dim=1)[0]

    poi_logits, time_preds, mask, encoder_outputs = model(
        gps, t_coarse, target_pois, target_times, coarse_lengths=coarse_lengths
    )

    print(f"POI logits shape: {poi_logits.shape}")
    print(f"Time predictions shape: {time_preds.shape}")
    print(f"Encoder outputs shape: {encoder_outputs.shape}")

    # Test if variable coarse lengths work in inference
    all_pois, all_times = model.inference(gps, t_coarse, coarse_lengths=coarse_lengths)
    for i, (pois, times) in enumerate(zip(all_pois, all_times)):
        coarse_len = coarse_lengths[i].item()
        print(f"Batch {i} (coarse length {coarse_len}): Generated {len(pois)} fine check-ins")

    # ------------------------------------------------------------
    # Test 3: Variable-length fine sequences during training
    # ------------------------------------------------------------
    print("\nTest 3: Variable-length fine sequences during training...")
    # Both coarse and fine sequences have variable lengths
    coarse_lengths = torch.tensor([6, 5, 4, 3])

    # Create variable-length target sequences
    max_target_len = 25
    target_pois = torch.randint(0, num_poi, (batch, max_target_len))
    target_times = torch.zeros(batch, max_target_len, 1)

    # Create times with sorting for each batch item separately
    for b in range(batch):
        target_times[b] = torch.sort(torch.rand(max_target_len, 1) * 10, dim=0)[0]

    # Set different target lengths
    target_lengths = torch.tensor([25, 20, 15, 10])

    # Forward pass with variable lengths for both coarse and fine sequences
    poi_logits, time_preds, mask, encoder_outputs = model(
        gps, t_coarse, target_pois, target_times,
        coarse_lengths=coarse_lengths,
        target_lengths=target_lengths
    )

    print(f"POI logits shape: {poi_logits.shape}")
    print(f"Generated mask sum per batch: {mask.sum(dim=1)}")
    print(f"Expected valid lengths: {target_lengths}")

    # Check if mask properly reflects the target lengths
    mask_lengths = mask.sum(dim=1).int()
    matches = (mask_lengths == target_lengths).all()
    print(f"Mask lengths match target lengths: {matches.item()}")

    # ------------------------------------------------------------
    # Test 4: Temperature effect on diversity
    # ------------------------------------------------------------
    print("\nTest 4: Testing temperature effect on diversity...")
    temps = [0.1, 1.0, 2.0]

    for temp in temps:
        all_pois, all_times = model.inference(gps, t_coarse, coarse_lengths=coarse_lengths, temperature=temp)

        # Calculate diversity metrics for each batch item
        for b in range(batch):
            if len(all_pois[b]) > 0:
                unique_ratio = len(set(all_pois[b])) / len(all_pois[b])
                print(f"Batch {b}, Temperature {temp}: Generated {len(all_pois[b])} check-ins, Unique POI ratio: {unique_ratio:.2f}")

    print("\n✓ Coarse2FineNet tests completed successfully!")

if __name__ == "__main__":
    test_coarse2fine()
