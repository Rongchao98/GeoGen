import math
import torch
import torch.nn as nn
import numpy as np
from types import SimpleNamespace
import torch.nn.functional as F


def get_timestep_embedding(timesteps, embedding_dim):
    assert len(timesteps.shape) == 1

    half_dim = embedding_dim // 2
    emb = np.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    emb = emb.to(device=timesteps.device)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # zero pad
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


class Attention(nn.Module):
    def __init__(self, embedding_dim):
        super(Attention, self).__init__()
        self.fc = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        # x shape: (batch_size, num_attributes, embedding_dim)
        weights = self.fc(x)  # shape: (batch_size, num_attributes, 1)
        # apply softmax along the attributes dimension
        weights = F.softmax(weights, dim=1)
        return weights


class WideAndDeep(nn.Module):
    def __init__(self, embedding_dim=128, hidden_dim=256):
        super(WideAndDeep, self).__init__()

        # Wide part (linear model for continuous attributes)
        self.wide_fc = nn.Linear(5, embedding_dim)

        # Deep part (neural network for categorical attributes)
        self.depature_embedding = nn.Embedding(288, hidden_dim)
        self.sid_embedding = nn.Embedding(257, hidden_dim)
        self.eid_embedding = nn.Embedding(257, hidden_dim)
        self.deep_fc1 = nn.Linear(hidden_dim*3, embedding_dim)
        self.deep_fc2 = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, attr):
        # Continuous attributes
        continuous_attrs = attr[:, 1:6]

        # Categorical attributes
        depature, sid, eid = attr[:, 0].long(
        ), attr[:, 6].long(), attr[:, 7].long()

        # Wide part
        wide_out = self.wide_fc(continuous_attrs)

        # Deep part
        depature_embed = self.depature_embedding(depature)
        sid_embed = self.sid_embedding(sid)
        eid_embed = self.eid_embedding(eid)
        categorical_embed = torch.cat(
            (depature_embed, sid_embed, eid_embed), dim=1)
        deep_out = F.relu(self.deep_fc1(categorical_embed))
        deep_out = self.deep_fc2(deep_out)
        # Combine wide and deep embeddings
        combined_embed = wide_out + deep_out

        return combined_embed


def nonlinearity(x):
    # swish
    return x * torch.sigmoid(x)


def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32,
                              num_channels=in_channels,
                              eps=1e-6,
                              affine=True)


class Upsample(nn.Module):
    def __init__(self, in_channels, with_conv=True):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x):
        x = torch.nn.functional.interpolate(x,
                                            scale_factor=2.0,
                                            mode="nearest")
        if self.with_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, in_channels, with_conv=True):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            # no asymmetric padding in torch conv, must do it ourselves
            self.conv = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=3,
                                        stride=2,
                                        padding=0)

    def forward(self, x):
        if self.with_conv:
            pad = (1, 1)
            x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.conv(x)
        else:
            x = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2)
        return x


class ResnetBlock(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels=None,
                 conv_shortcut=False,
                 dropout=0.1,
                 temb_channels=512):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = Normalize(in_channels)
        self.conv1 = torch.nn.Conv1d(in_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        self.temb_proj = torch.nn.Linear(temb_channels, out_channels)
        self.norm2 = Normalize(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv1d(out_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv1d(in_channels,
                                                     out_channels,
                                                     kernel_size=3,
                                                     stride=1,
                                                     padding=1)
            else:
                self.nin_shortcut = torch.nn.Conv1d(in_channels,
                                                    out_channels,
                                                    kernel_size=1,
                                                    stride=1,
                                                    padding=0)

    def forward(self, x, temb):
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)
        h = h + self.temb_proj(nonlinearity(temb))[:, :, None]
        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x + h


class AttnBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)
        b, c, w = q.shape
        q = q.permute(0, 2, 1)  # b,hw,c
        w_ = torch.bmm(q, k)  # b,hw,hw    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        w_ = w_ * (int(c)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)
        # attend to values
        w_ = w_.permute(0, 2, 1)  # b,hw,hw (first hw of k, second of q)
        h_ = torch.bmm(v, w_)
        h_ = h_.reshape(b, c, w)

        h_ = self.proj_out(h_)

        return x + h_


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(
            config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.traj_length
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps

        if config.model.type == 'bayesian':
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))

        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # timestep embedding
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(self.ch, self.temb_ch),
            torch.nn.Linear(self.temb_ch, self.temb_ch),
        ])

        # downsampling
        self.conv_in = torch.nn.Conv1d(in_channels,
                                       self.ch,
                                       kernel_size=3,
                                       stride=1,
                                       padding=1)

        curr_res = resolution
        in_ch_mult = (1, ) + ch_mult
        self.down = nn.ModuleList()
        block_in = None
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(in_channels=block_in,
                                out_channels=block_out,
                                temb_channels=self.temb_ch,
                                dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    ResnetBlock(in_channels=block_in + skip_in,
                                out_channels=block_out,
                                temb_channels=self.temb_ch,
                                dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # prepend to get consistent order

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv1d(block_in,
                                        out_ch,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x, t, extra_embed=None):
        assert x.shape[2] == self.resolution

        # timestep embedding
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)
        if extra_embed is not None:
            temb = temb + extra_embed

        # downsampling
        hs = [self.conv_in(x)]
        # print(hs[-1].shape)
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                # print(i_level, i_block, h.shape)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        # print(hs[-1].shape)
        # print(len(hs))
        h = hs[-1]  # [10, 256, 4, 4]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)
        # print(h.shape)
        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                ht = hs.pop()
                if ht.size(-1) != h.size(-1):
                    h = torch.nn.functional.pad(h,
                                                (0, ht.size(-1) - h.size(-1)))
                h = self.up[i_level].block[i_block](torch.cat([h, ht], dim=1),
                                                    temb)
                # print(i_level, i_block, h.shape)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # end
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class Guide_UNet(nn.Module):
    def __init__(self, config):
        super(Guide_UNet, self).__init__()
        self.config = config
        self.ch = config.model.ch * 4
        self.attr_dim = config.model.attr_dim
        self.guidance_scale = config.model.guidance_scale
        self.unet = Model(config)
        # self.guide_emb = Guide_Embedding(self.attr_dim, self.ch)
        # self.place_emb = Place_Embedding(self.attr_dim, self.ch)
        self.guide_emb = WideAndDeep(self.ch)
        self.place_emb = WideAndDeep(self.ch)

    def forward(self, x, t, attr=None):
        guide_emb = self.guide_emb(attr)
        place_vector = torch.zeros(attr.shape, device=attr.device)
        place_emb = self.place_emb(place_vector)
        cond_noise = self.unet(x, t, guide_emb)
        uncond_noise = self.unet(x, t, place_emb)
        pred_noise = cond_noise + self.guidance_scale * (cond_noise -
                                                         uncond_noise)
        return pred_noise

class Uncond_UNet(nn.Module):
    def __init__(self, config):
        super(Uncond_UNet, self).__init__()
        self.unet = Model(config)

    def forward(self, x, t):
        return self.unet(x, t)

class LM_Diff(nn.Module):
    """
    LM-Diff: Latent Movement Diffusion Denoiser
    
    A specialized denoiser for latent movement sequence modeling that incorporates:
    1. Movement-aware temporal encoding 
    2. Spatial-temporal attention mechanisms
    3. Movement dynamics modeling
    
    This is designed for Stage 1 coarse-grained movement trajectory generation.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.traj_length
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps

        if config.model.type == 'bayesian':
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))

        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # Movement-aware components
        self.movement_encoder = MovementEncoder(in_channels, ch)
        self.spatial_temporal_attention = SpatialTemporalAttention(ch)
        self.movement_dynamics = MovementDynamicsModule(ch)

        # timestep embedding
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(self.ch, self.temb_ch),
            torch.nn.Linear(self.temb_ch, self.temb_ch),
        ])

        # downsampling
        self.conv_in = torch.nn.Conv1d(in_channels,
                                       self.ch,
                                       kernel_size=3,
                                       stride=1,
                                       padding=1)

        curr_res = resolution
        in_ch_mult = (1, ) + ch_mult
        self.down = nn.ModuleList()
        block_in = None
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(
                    MovementAwareResnetBlock(in_channels=block_in,
                                           out_channels=block_out,
                                           temb_channels=self.temb_ch,
                                           dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(MovementAttnBlock(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = MovementAwareResnetBlock(in_channels=block_in,
                                                   out_channels=block_in,
                                                   temb_channels=self.temb_ch,
                                                   dropout=dropout)
        self.mid.attn_1 = MovementAttnBlock(block_in)
        self.mid.block_2 = MovementAwareResnetBlock(in_channels=block_in,
                                                   out_channels=block_in,
                                                   temb_channels=self.temb_ch,
                                                   dropout=dropout)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    MovementAwareResnetBlock(in_channels=block_in + skip_in,
                                           out_channels=block_out,
                                           temb_channels=self.temb_ch,
                                           dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(MovementAttnBlock(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # prepend to get consistent order

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv1d(block_in,
                                        out_ch,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x, t):
        assert x.shape[2] == self.resolution

        # Movement-aware encoding
        movement_features = self.movement_encoder(x)
        
        # timestep embedding
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)

        # Apply spatial-temporal attention
        x = self.spatial_temporal_attention(x, movement_features)
        
        # Apply movement dynamics
        x = self.movement_dynamics(x, temb)

        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                ht = hs.pop()
                if ht.size(-1) != h.size(-1):
                    h = torch.nn.functional.pad(h,
                                                (0, ht.size(-1) - h.size(-1)))
                h = self.up[i_level].block[i_block](torch.cat([h, ht], dim=1),
                                                    temb)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # end
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class Guide_UNet(nn.Module):
    def __init__(self, config):
        super(Guide_UNet, self).__init__()
        self.config = config
        self.ch = config.model.ch * 4
        self.attr_dim = config.model.attr_dim
        self.guidance_scale = config.model.guidance_scale
        self.unet = Model(config)
        # self.guide_emb = Guide_Embedding(self.attr_dim, self.ch)
        # self.place_emb = Place_Embedding(self.attr_dim, self.ch)
        self.guide_emb = WideAndDeep(self.ch)
        self.place_emb = WideAndDeep(self.ch)

    def forward(self, x, t, attr=None):
        guide_emb = self.guide_emb(attr)
        place_vector = torch.zeros(attr.shape, device=attr.device)
        place_emb = self.place_emb(place_vector)
        cond_noise = self.unet(x, t, guide_emb)
        uncond_noise = self.unet(x, t, place_emb)
        pred_noise = cond_noise + self.guidance_scale * (cond_noise -
                                                         uncond_noise)
        return pred_noise

class Uncond_UNet(nn.Module):
    def __init__(self, config):
        super(Uncond_UNet, self).__init__()
        self.unet = Model(config)

    def forward(self, x, t):
        return self.unet(x, t)

class LM_Diff(nn.Module):
    """
    LM-Diff: Latent Movement Diffusion Denoiser
    
    A specialized denoiser for latent movement sequence modeling that incorporates:
    1. Movement-aware temporal encoding 
    2. Spatial-temporal attention mechanisms
    3. Movement dynamics modeling
    
    This is designed for Stage 1 coarse-grained movement trajectory generation.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.traj_length
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps

        if config.model.type == 'bayesian':
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))

        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # Movement-aware components
        self.movement_encoder = MovementEncoder(in_channels, ch)
        self.spatial_temporal_attention = SpatialTemporalAttention(ch)
        self.movement_dynamics = MovementDynamicsModule(ch)

        # timestep embedding
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(self.ch, self.temb_ch),
            torch.nn.Linear(self.temb_ch, self.temb_ch),
        ])

        # downsampling
        self.conv_in = torch.nn.Conv1d(in_channels,
                                       self.ch,
                                       kernel_size=3,
                                       stride=1,
                                       padding=1)

        curr_res = resolution
        in_ch_mult = (1, ) + ch_mult
        self.down = nn.ModuleList()
        block_in = None
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(in_channels=block_in,
                                out_channels=block_out,
                                temb_channels=self.temb_ch,
                                dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    ResnetBlock(in_channels=block_in + skip_in,
                                out_channels=block_out,
                                temb_channels=self.temb_ch,
                                dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # prepend to get consistent order

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv1d(block_in,
                                        out_ch,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x, t):
        assert x.shape[2] == self.resolution

        # Movement-aware encoding
        movement_features = self.movement_encoder(x)
        
        # timestep embedding
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)

        # Apply spatial-temporal attention
        x = self.spatial_temporal_attention(x, movement_features)
        
        # Apply movement dynamics
        x = self.movement_dynamics(x, temb)

        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                ht = hs.pop()
                if ht.size(-1) != h.size(-1):
                    h = torch.nn.functional.pad(h,
                                                (0, ht.size(-1) - h.size(-1)))
                h = self.up[i_level].block[i_block](torch.cat([h, ht], dim=1),
                                                    temb)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # end
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class Guide_UNet(nn.Module):
    def __init__(self, config):
        super(Guide_UNet, self).__init__()
        self.config = config
        self.ch = config.model.ch * 4
        self.attr_dim = config.model.attr_dim
        self.guidance_scale = config.model.guidance_scale
        self.unet = Model(config)
        # self.guide_emb = Guide_Embedding(self.attr_dim, self.ch)
        # self.place_emb = Place_Embedding(self.attr_dim, self.ch)
        self.guide_emb = WideAndDeep(self.ch)
        self.place_emb = WideAndDeep(self.ch)

    def forward(self, x, t, attr=None):
        guide_emb = self.guide_emb(attr)
        place_vector = torch.zeros(attr.shape, device=attr.device)
        place_emb = self.place_emb(place_vector)
        cond_noise = self.unet(x, t, guide_emb)
        uncond_noise = self.unet(x, t, place_emb)
        pred_noise = cond_noise + self.guidance_scale * (cond_noise -
                                                         uncond_noise)
        return pred_noise

class Uncond_UNet(nn.Module):
    def __init__(self, config):
        super(Uncond_UNet, self).__init__()
        self.unet = Model(config)

    def forward(self, x, t):
        return self.unet(x, t)

class LM_Diff(nn.Module):
    """
    LM-Diff: Latent Movement Diffusion Denoiser
    
    A specialized denoiser for latent movement sequence modeling that incorporates:
    1. Movement-aware temporal encoding 
    2. Spatial-temporal attention mechanisms
    3. Movement dynamics modeling
    
    This is designed for Stage 1 coarse-grained movement trajectory generation.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.traj_length
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps

        if config.model.type == 'bayesian':
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))

        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # Movement-aware components
        self.movement_encoder = MovementEncoder(in_channels, ch)
        self.spatial_temporal_attention = SpatialTemporalAttention(ch)
        self.movement_dynamics = MovementDynamicsModule(ch)

        # timestep embedding
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(self.ch, self.temb_ch),
            torch.nn.Linear(self.temb_ch, self.temb_ch),
        ])

        # downsampling
        self.conv_in = torch.nn.Conv1d(in_channels,
                                       self.ch,
                                       kernel_size=3,
                                       stride=1,
                                       padding=1)

        curr_res = resolution
        in_ch_mult = (1, ) + ch_mult
        self.down = nn.ModuleList()
        block_in = None
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(in_channels=block_in,
                                out_channels=block_out,
                                temb_channels=self.temb_ch,
                                dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    ResnetBlock(in_channels=block_in + skip_in,
                                out_channels=block_out,
                                temb_channels=self.temb_ch,
                                dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # prepend to get consistent order

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv1d(block_in,
                                        out_ch,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x, t):
        assert x.shape[2] == self.resolution

        # Movement-aware encoding
        movement_features = self.movement_encoder(x)
        
        # timestep embedding
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)

        # Apply spatial-temporal attention
        x = self.spatial_temporal_attention(x, movement_features)
        
        # Apply movement dynamics
        x = self.movement_dynamics(x, temb)

        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                ht = hs.pop()
                if ht.size(-1) != h.size(-1):
                    h = torch.nn.functional.pad(h,
                                                (0, ht.size(-1) - h.size(-1)))
                h = self.up[i_level].block[i_block](torch.cat([h, ht], dim=1),
                                                    temb)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # end
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class Guide_UNet(nn.Module):
    def __init__(self, config):
        super(Guide_UNet, self).__init__()
        self.config = config
        self.ch = config.model.ch * 4
        self.attr_dim = config.model.attr_dim
        self.guidance_scale = config.model.guidance_scale
        self.unet = Model(config)
        # self.guide_emb = Guide_Embedding(self.attr_dim, self.ch)
        # self.place_emb = Place_Embedding(self.attr_dim, self.ch)
        self.guide_emb = WideAndDeep(self.ch)
        self.place_emb = WideAndDeep(self.ch)

    def forward(self, x, t, attr=None):
        guide_emb = self.guide_emb(attr)
        place_vector = torch.zeros(attr.shape, device=attr.device)
        place_emb = self.place_emb(place_vector)
        cond_noise = self.unet(x, t, guide_emb)
        uncond_noise = self.unet(x, t, place_emb)
        pred_noise = cond_noise + self.guidance_scale * (cond_noise -
                                                         uncond_noise)
        return pred_noise

class Uncond_UNet(nn.Module):
    def __init__(self, config):
        super(Uncond_UNet, self).__init__()
        self.unet = Model(config)

    def forward(self, x, t):
        return self.unet(x, t)

class LM_Diff(nn.Module):
    """
    LM-Diff: Latent Movement Diffusion Denoiser
    
    A specialized denoiser for latent movement sequence modeling that incorporates:
    1. Movement-aware temporal encoding 
    2. Spatial-temporal attention mechanisms
    3. Movement dynamics modeling
    
    This is designed for Stage 1 coarse-grained movement trajectory generation.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.traj_length
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps

        if config.model.type == 'bayesian':
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))

        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # Novel Components
        self.hierarchical_movement_encoder = HierarchicalMovementEncoder(in_channels, ch)
        self.physics_informed_module = PhysicsInformedMovement(ch)
        self.adaptive_attention = AdaptiveTemporalSpatialAttention(ch)
        self.movement_mode_detector = MovementModeDetector(ch)
        self.geographic_context = GeographicContextEncoder(ch)
        
        # Enhanced timestep embedding with movement awareness
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(self.ch, self.temb_ch),
            torch.nn.Linear(self.temb_ch, self.temb_ch),
        ])
        
        # Movement-aware input processing
        self.conv_in = MovementAwareConv1d(in_channels, self.ch, kernel_size=3, padding=1)

        # Build U-Net with enhanced blocks
        curr_res = resolution
        in_ch_mult = (1, ) + ch_mult
        self.down = nn.ModuleList()
        
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            
            for i_block in range(self.num_res_blocks):
                block.append(
                    PhysicsInformedResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout
                    ))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(HierarchicalAttnBlock(block_in))
                    
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # Enhanced middle block with movement mode switching
        self.mid = nn.Module()
        self.mid.block_1 = PhysicsInformedResnetBlock(
            in_channels=block_in, out_channels=block_in,
            temb_channels=self.temb_ch, dropout=dropout)
        self.mid.mode_switch = MovementModeSwitcher(block_in)
        self.mid.attn_1 = HierarchicalAttnBlock(block_in)
        self.mid.block_2 = PhysicsInformedResnetBlock(
            in_channels=block_in, out_channels=block_in,
            temb_channels=self.temb_ch, dropout=dropout)

        # Upsampling path
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    PhysicsInformedResnetBlock(
                        in_channels=block_in + skip_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(HierarchicalAttnBlock(block_in))
                    
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)

        # Physics-constrained output
        self.norm_out = Normalize(block_in)
        self.conv_out = PhysicsConstrainedOutput(block_in, out_ch)

    def forward(self, x, t):
        assert x.shape[2] == self.resolution

        # Hierarchical movement feature extraction
        movement_features = self.hierarchical_movement_encoder(x)
        
        # Physics-informed constraints
        physics_features = self.physics_informed_module(x, movement_features)
        
        # Movement mode detection
        mode_weights = self.movement_mode_detector(x)
        
        # Geographic context
        geo_context = self.geographic_context(x)
        
        # Enhanced timestep embedding
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)

        # Adaptive attention with all contexts
        x_enhanced = self.adaptive_attention(x, movement_features, physics_features, geo_context)
        
        # Movement-aware input processing
        h = self.conv_in(x_enhanced, movement_features)
        hs = [h]

        # Downsampling with physics constraints
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](h, temb, physics_features)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h, mode_weights)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # Enhanced middle processing
        h = hs[-1]
        h = self.mid.block_1(h, temb, physics_features)
        h = self.mid.mode_switch(h, mode_weights)
        h = self.mid.attn_1(h, mode_weights)
        h = self.mid.block_2(h, temb, physics_features)

        # Upsampling with skip connections
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                ht = hs.pop()
                if ht.size(-1) != h.size(-1):
                    h = torch.nn.functional.pad(h, (0, ht.size(-1) - h.size(-1)))
                h = self.up[i_level].block[i_block](torch.cat([h, ht], dim=1), temb, physics_features)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h, mode_weights)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # Physics-constrained output
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class Guide_UNet(nn.Module):
    def __init__(self, config):
        super(Guide_UNet, self).__init__()
        self.config = config
        self.ch = config.model.ch * 4
        self.attr_dim = config.model.attr_dim
        self.guidance_scale = config.model.guidance_scale
        self.unet = Model(config)
        # self.guide_emb = Guide_Embedding(self.attr_dim, self.ch)
        # self.place_emb = Place_Embedding(self.attr_dim, self.ch)
        self.guide_emb = WideAndDeep(self.ch)
        self.place_emb = WideAndDeep(self.ch)

    def forward(self, x, t, attr=None):
        guide_emb = self.guide_emb(attr)
        place_vector = torch.zeros(attr.shape, device=attr.device)
        place_emb = self.place_emb(place_vector)
        cond_noise = self.unet(x, t, guide_emb)
        uncond_noise = self.unet(x, t, place_emb)
        pred_noise = cond_noise + self.guidance_scale * (cond_noise -
                                                         uncond_noise)
        return pred_noise

class Uncond_UNet(nn.Module):
    def __init__(self, config):
        super(Uncond_UNet, self).__init__()
        self.unet = Model(config)

    def forward(self, x, t):
        return self.unet(x, t)

class LM_Diff(nn.Module):
    """
    LM-Diff: Latent Movement Diffusion Denoiser
    
    A specialized denoiser for latent movement sequence modeling that incorporates:
    1. Movement-aware temporal encoding 
    2. Spatial-temporal attention mechanisms
    3. Movement dynamics modeling
    
    This is designed for Stage 1 coarse-grained movement trajectory generation.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.traj_length
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps

        if config.model.type == 'bayesian':
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))

        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # Novel Components
        self.hierarchical_movement_encoder = HierarchicalMovementEncoder(in_channels, ch)
        self.physics_informed_module = PhysicsInformedMovement(ch)
        self.adaptive_attention = AdaptiveTemporalSpatialAttention(ch)
        self.movement_mode_detector = MovementModeDetector(ch)
        self.geographic_context = GeographicContextEncoder(ch)
        
        # Enhanced timestep embedding with movement awareness
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(self.ch, self.temb_ch),
            torch.nn.Linear(self.temb_ch, self.temb_ch),
        ])
        
        # Movement-aware input processing
        self.conv_in = MovementAwareConv1d(in_channels, self.ch, kernel_size=3, padding=1)

        # Build U-Net with enhanced blocks
        curr_res = resolution
        in_ch_mult = (1, ) + ch_mult
        self.down = nn.ModuleList()
        
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            
            for i_block in range(self.num_res_blocks):
                block.append(
                    PhysicsInformedResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout
                    ))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(HierarchicalAttnBlock(block_in))
                    
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # Enhanced middle block with movement mode switching
        self.mid = nn.Module()
        self.mid.block_1 = PhysicsInformedResnetBlock(
            in_channels=block_in, out_channels=block_in,
            temb_channels=self.temb_ch, dropout=dropout)
        self.mid.mode_switch = MovementModeSwitcher(block_in)
        self.mid.attn_1 = HierarchicalAttnBlock(block_in)
        self.mid.block_2 = PhysicsInformedResnetBlock(
            in_channels=block_in, out_channels=block_in,
            temb_channels=self.temb_ch, dropout=dropout)

        # Upsampling path
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    PhysicsInformedResnetBlock(
                        in_channels=block_in + skip_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(HierarchicalAttnBlock(block_in))
                    
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)

        # Physics-constrained output
        self.norm_out = Normalize(block_in)
        self.conv_out = PhysicsConstrainedOutput(block_in, out_ch)

    def forward(self, x, t):
        assert x.shape[2] == self.resolution

        # Hierarchical movement feature extraction
        movement_features = self.hierarchical_movement_encoder(x)
        
        # Physics-informed constraints
        physics_features = self.physics_informed_module(x, movement_features)
        
        # Movement mode detection
        mode_weights = self.movement_mode_detector(x)
        
        # Geographic context
        geo_context = self.geographic_context(x)
        
        # Enhanced timestep embedding
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)

        # Adaptive attention with all contexts
        x_enhanced = self.adaptive_attention(x, movement_features, physics_features, geo_context)
        
        # Movement-aware input processing
        h = self.conv_in(x_enhanced, movement_features)
        hs = [h]

        # Downsampling with physics constraints
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](h, temb, physics_features)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h, mode_weights)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # Enhanced middle processing
        h = hs[-1]
        h = self.mid.block_1(h, temb, physics_features)
        h = self.mid.mode_switch(h, mode_weights)
        h = self.mid.attn_1(h, mode_weights)
        h = self.mid.block_2(h, temb, physics_features)

        # Upsampling with skip connections
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                ht = hs.pop()
                if ht.size(-1) != h.size(-1):
                    h = torch.nn.functional.pad(h, (0, ht.size(-1) - h.size(-1)))
                h = self.up[i_level].block[i_block](torch.cat([h, ht], dim=1), temb, physics_features)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h, mode_weights)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # Physics-constrained output
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class Guide_UNet(nn.Module):
    def __init__(self, config):
        super(Guide_UNet, self).__init__()
        self.config = config
        self.ch = config.model.ch * 4
        self.attr_dim = config.model.attr_dim
        self.guidance_scale = config.model.guidance_scale
        self.unet = Model(config)
        # self.guide_emb = Guide_Embedding(self.attr_dim, self.ch)
        # self.place_emb = Place_Embedding(self.attr_dim, self.ch)
        self.guide_emb = WideAndDeep(self.ch)
        self.place_emb = WideAndDeep(self.ch)

    def forward(self, x, t, attr=None):
        guide_emb = self.guide_emb(attr)
        place_vector = torch.zeros(attr.shape, device=attr.device)
        place_emb = self.place_emb(place_vector)
        cond_noise = self.unet(x, t, guide_emb)
        uncond_noise = self.unet(x, t, place_emb)
        pred_noise = cond_noise + self.guidance_scale * (cond_noise -
                                                         uncond_noise)
        return pred_noise

class Uncond_UNet(nn.Module):
    def __init__(self, config):
        super(Uncond_UNet, self).__init__()
        self.unet = Model(config)

    def forward(self, x, t):
        return self.unet(x, t)

class LM_Diff(nn.Module):
    """
    LM-Diff: Latent Movement Diffusion Denoiser
    
    A specialized denoiser for latent movement sequence modeling that incorporates:
    1. Movement-aware temporal encoding 
    2. Spatial-temporal attention mechanisms
    3. Movement dynamics modeling
    
    This is designed for Stage 1 coarse-grained movement trajectory generation.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.traj_length
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps

        if config.model.type == 'bayesian':
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))

        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # Novel Components
        self.hierarchical_movement_encoder = HierarchicalMovementEncoder(in_channels, ch)
        self.physics_informed_module = PhysicsInformedMovement(ch)
        self.adaptive_attention = AdaptiveTemporalSpatialAttention(ch)
        self.movement_mode_detector = MovementModeDetector(ch)
        self.geographic_context = GeographicContextEncoder(ch)
        
        # Enhanced timestep embedding with movement awareness
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(self.ch, self.temb_ch),
            torch.nn.Linear(self.temb_ch, self.temb_ch),
        ])
        
        # Movement-aware input processing
        self.conv_in = MovementAwareConv1d(in_channels, self.ch, kernel_size=3, padding=1)

        # Build U-Net with enhanced blocks
        curr_res = resolution
        in_ch_mult = (1, ) + ch_mult
        self.down = nn.ModuleList()
        
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            
            for i_block in range(self.num_res_blocks):
                block.append(
                    PhysicsInformedResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout
                    ))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(HierarchicalAttnBlock(block_in))
                    
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # Enhanced middle block with movement mode switching
        self.mid = nn.Module()
        self.mid.block_1 = PhysicsInformedResnetBlock(
            in_channels=block_in, out_channels=block_in,
            temb_channels=self.temb_ch, dropout=dropout)
        self.mid.mode_switch = MovementModeSwitcher(block_in)
        self.mid.attn_1 = HierarchicalAttnBlock(block_in)
        self.mid.block_2 = PhysicsInformedResnetBlock(
            in_channels=block_in, out_channels=block_in,
            temb_channels=self.temb_ch, dropout=dropout)

        # Upsampling path
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    PhysicsInformedResnetBlock(
                        in_channels=block_in + skip_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(HierarchicalAttnBlock(block_in))
                    
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)

        # Physics-constrained output
        self.norm_out = Normalize(block_in)
        self.conv_out = PhysicsConstrainedOutput(block_in, out_ch)

    def forward(self, x, t):
        assert x.shape[2] == self.resolution

        # Hierarchical movement feature extraction
        movement_features = self.hierarchical_movement_encoder(x)
        
        # Physics-informed constraints
        physics_features = self.physics_informed_module(x, movement_features)
        
        # Movement mode detection
        mode_weights = self.movement_mode_detector(x)
        
        # Geographic context
        geo_context = self.geographic_context(x)
        
        # Enhanced timestep embedding
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)

        # Adaptive attention with all contexts
        x_enhanced = self.adaptive_attention(x, movement_features, physics_features, geo_context)
        
        # Movement-aware input processing
        h = self.conv_in(x_enhanced, movement_features)
        hs = [h]

        # Downsampling with physics constraints
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](h, temb, physics_features)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h, mode_weights)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # Enhanced middle processing
        h = hs[-1]
        h = self.mid.block_1(h, temb, physics_features)
        h = self.mid.mode_switch(h, mode_weights)
        h = self.mid.attn_1(h, mode_weights)
        h = self.mid.block_2(h, temb, physics_features)

        # Upsampling with skip connections
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                ht = hs.pop()
                if ht.size(-1) != h.size(-1):
                    h = torch.nn.functional.pad(h, (0, ht.size(-1) - h.size(-1)))
                h = self.up[i_level].block[i_block](torch.cat([h, ht], dim=1), temb, physics_features)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h, mode_weights)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # Physics-constrained output
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class Guide_UNet(nn.Module):
    def __init__(self, config):
        super(Guide_UNet, self).__init__()
        self.config = config
        self.ch = config.model.ch * 4
        self.attr_dim = config.model.attr_dim
        self.guidance_scale = config.model.guidance_scale
        self.unet = Model(config)
        # self.guide_emb = Guide_Embedding(self.attr_dim, self.ch)
        # self.place_emb = Place_Embedding(self.attr_dim, self.ch)
        self.guide_emb = WideAndDeep(self.ch)
        self.place_emb = WideAndDeep(self.ch)

    def forward(self, x, t, attr=None):
        guide_emb = self.guide_emb(attr)
        place_vector = torch.zeros(attr.shape, device=attr.device)
        place_emb = self.place_emb(place_vector)
        cond_noise = self.unet(x, t, guide_emb)
        uncond_noise = self.unet(x, t, place_emb)
        pred_noise = cond_noise + self.guidance_scale * (cond_noise -
                                                         uncond_noise)
        return pred_noise

class Uncond_UNet(nn.Module):
    def __init__(self, config):
        super(Uncond_UNet, self).__init__()
        self.unet = Model(config)

    def forward(self, x, t):
        return self.unet(x, t)

class LM_Diff(nn.Module):
    """
    LM-Diff: Latent Movement Diffusion Denoiser
    
    A specialized denoiser for latent movement sequence modeling that incorporates:
    1. Movement-aware temporal encoding 
    2. Spatial-temporal attention mechanisms
    3. Movement dynamics modeling
    
    This is designed for Stage 1 coarse-grained movement trajectory generation.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.traj_length
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps

        if config.model.type == 'bayesian':
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))

        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # Novel Components
        self.hierarchical_movement_encoder = HierarchicalMovementEncoder(in_channels, ch)
        self.physics_informed_module = PhysicsInformedMovement(ch)
        self.adaptive_attention = AdaptiveTemporalSpatialAttention(ch)
        self.movement_mode_detector = MovementModeDetector(ch)
        self.geographic_context = GeographicContextEncoder(ch)
        
        # Enhanced timestep embedding with movement awareness
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(self.ch, self.temb_ch),
            torch.nn.Linear(self.temb_ch, self.temb_ch),
        ])
        
        # Movement-aware input processing
        self.conv_in = MovementAwareConv1d(in_channels, self.ch, kernel_size=3, padding=1)

        # Build U-Net with enhanced blocks
        curr_res = resolution
        in_ch_mult = (1, ) + ch_mult
        self.down = nn.ModuleList()
        
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            
            for i_block in range(self.num_res_blocks):
                block.append(
                    PhysicsInformedResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout
                    ))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(HierarchicalAttnBlock(block_in))
                    
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # Enhanced middle block with movement mode switching
        self.mid = nn.Module()
        self.mid.block_1 = PhysicsInformedResnetBlock(
            in_channels=block_in, out_channels=block_in,
            temb_channels=self.temb_ch, dropout=dropout)
        self.mid.mode_switch = MovementModeSwitcher(block_in)
        self.mid.attn_1 = HierarchicalAttnBlock(block_in)
        self.mid.block_2 = PhysicsInformedResnetBlock(
            in_channels=block_in, out_channels=block_in,
            temb_channels=self.temb_ch, dropout=dropout)

        # Upsampling path
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    PhysicsInformedResnetBlock(
                        in_channels=block_in + skip_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(HierarchicalAttnBlock(block_in))
                    
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)

        # Physics-constrained output
        self.norm_out = Normalize(block_in)
        self.conv_out = PhysicsConstrainedOutput(block_in, out_ch)

    def forward(self, x, t):
        assert x.shape[2] == self.resolution

        # Hierarchical movement feature extraction
        movement_features = self.hierarchical_movement_encoder(x)
        
        # Physics-informed constraints
        physics_features = self.physics_informed_module(x, movement_features)
        
        # Movement mode detection
        mode_weights = self.movement_mode_detector(x)
        
        # Geographic context
        geo_context = self.geographic_context(x)
        
        # Enhanced timestep embedding
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)

        # Adaptive attention with all contexts
        x_enhanced = self.adaptive_attention(x, movement_features, physics_features, geo_context)
        
        # Movement-aware input processing
        h = self.conv_in(x_enhanced, movement_features)
        hs = [h]

        # Downsampling with physics constraints
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](h, temb, physics_features)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h, mode_weights)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # Enhanced middle processing
        h = hs[-1]
        h = self.mid.block_1(h, temb, physics_features)
        h = self.mid.mode_switch(h, mode_weights)
        h = self.mid.attn_1(h, mode_weights)
        h = self.mid.block_2(h, temb, physics_features)

        # Upsampling with skip connections
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                ht = hs.pop()
                if ht.size(-1) != h.size(-1):
                    h = torch.nn.functional.pad(h, (0, ht.size(-1) - h.size(-1)))
                h = self.up[i_level].block[i_block](torch.cat([h, ht], dim=1), temb, physics_features)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h, mode_weights)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # Physics-constrained output
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)

        return h


# ============================================================================
# COMPLETE NOVEL DESIGN: Adaptive Physics-Informed Hierarchical Movement Diffusion (APHIMD)
# ============================================================================

class APHIMD_UNet(nn.Module):
    """
    Adaptive Physics-Informed Hierarchical Movement Diffusion U-Net
    
    Novel Architecture Features:
    1. Multi-Scale Movement Hierarchies (Local, Regional, Global)
    2. Adaptive Physics Constraints with Learnable Parameters
    3. Context-Aware Spatial-Temporal Attention
    4. Movement Mode Discovery and Adaptation
    5. Geographic Knowledge Integration
    6. Uncertainty-Aware Trajectory Generation
    """
    
    def __init__(self, args):
        super(APHIMD_UNet, self).__init__()
        self.args = args
        
        # Core dimensions
        self.in_channels = args.diff_input_size  # 3 for (lat, lon, poi_id)
        self.hidden_dim = 256
        self.movement_dim = 128
        self.time_dim = 64
        self.context_dim = 64
        
        # 1. HIERARCHICAL MOVEMENT ENCODING
        # Multi-scale movement patterns at different temporal resolutions
        self.local_encoder = MovementScaleEncoder(self.in_channels, self.movement_dim, scale='local')
        self.regional_encoder = MovementScaleEncoder(self.in_channels, self.movement_dim, scale='regional') 
        self.global_encoder = MovementScaleEncoder(self.in_channels, self.movement_dim, scale='global')
        
        # 2. ADAPTIVE PHYSICS ENGINE
        # Learnable physics constraints that adapt to data patterns
        self.physics_engine = AdaptivePhysicsEngine(self.movement_dim)
        
        # 3. CONTEXT-AWARE ATTENTION
        # Attention that considers geographic, temporal, and movement contexts
        self.context_attention = ContextAwareAttention(
            self.movement_dim, num_heads=8, context_dim=self.context_dim
        )
        
        # 4. MOVEMENT MODE DISCOVERY
        # Automatically discovers and adapts to different movement patterns
        self.mode_discovery = MovementModeDiscovery(self.movement_dim, num_modes=8)
        
        # 5. GEOGRAPHIC KNOWLEDGE INTEGRATION
        # Incorporates geographic constraints and POI relationships
        self.geo_knowledge = GeographicKnowledgeModule(self.movement_dim)
        
        # 6. UNCERTAINTY-AWARE GENERATION
        # Models trajectory uncertainty for robust generation
        self.uncertainty_module = TrajectoryUncertaintyModule(self.movement_dim)
        
        # 7. ADAPTIVE FUSION NETWORK
        # Intelligently combines all components
        self.fusion_network = AdaptiveFusionNetwork(
            local_dim=self.movement_dim,
            regional_dim=self.movement_dim, 
            global_dim=self.movement_dim,
            physics_dim=self.movement_dim,
            context_dim=self.movement_dim,
            output_dim=self.hidden_dim
        )
        
        # 8. ENHANCED U-NET BACKBONE
        # Modified U-Net with residual connections and attention
        self.enhanced_unet = EnhancedUNetBackbone(
            input_dim=self.in_channels,
            hidden_dim=self.hidden_dim,
            time_dim=self.time_dim
        )
        
        # Time embedding with sinusoidal encoding
        self.time_encoder = SinusoidalTimeEmbedding(self.time_dim)
        
    def forward(self, x, t, context=None):
        """
        Forward pass through APHIMD
        
        Args:
            x: [batch_size, seq_len, features] - trajectory data
            t: [batch_size] - diffusion timestep  
            context: Optional context information (POI features, user info, etc.)
            
        Returns:
            noise_pred: [batch_size, seq_len, features] - predicted noise
            uncertainty: [batch_size, seq_len, features] - trajectory uncertainty
        """
        batch_size, seq_len, features = x.shape
        
        # Time embedding
        t_emb = self.time_encoder(t)  # [batch, time_dim]
        
        # 1. HIERARCHICAL MOVEMENT ENCODING
        local_features = self.local_encoder(x)      # Local movement patterns
        regional_features = self.regional_encoder(x)  # Regional trends  
        global_features = self.global_encoder(x)    # Global trajectories
        
        # 2. ADAPTIVE PHYSICS CONSTRAINTS
        physics_features = self.physics_engine(x, local_features)
        
        # 3. CONTEXT-AWARE ATTENTION  
        context_features = self.context_attention(
            local_features, regional_features, global_features, context
        )
        
        # 4. MOVEMENT MODE DISCOVERY
        mode_features, mode_weights = self.mode_discovery(context_features)
        
        # 5. GEOGRAPHIC KNOWLEDGE INTEGRATION
        geo_features = self.geo_knowledge(x, context_features)
        
        # 6. UNCERTAINTY ESTIMATION
        uncertainty_features = self.uncertainty_module(context_features)
        
        # 7. ADAPTIVE FUSION
        fused_features = self.fusion_network(
            local_features=local_features,
            regional_features=regional_features,
            global_features=global_features,
            physics_features=physics_features,
            context_features=context_features,
            mode_features=mode_features,
            geo_features=geo_features,
            uncertainty_features=uncertainty_features,
            time_emb=t_emb
        )
        
        # 8. ENHANCED U-NET GENERATION
        noise_pred = self.enhanced_unet(x, fused_features, t_emb)
        
        # Uncertainty estimation for robust generation
        uncertainty = self.uncertainty_module.predict_uncertainty(fused_features)
        
        return noise_pred, uncertainty


class MovementScaleEncoder(nn.Module):
    """Encodes movement patterns at different temporal scales"""
    
    def __init__(self, input_dim, output_dim, scale='local'):
        super().__init__()
        self.scale = scale
        
        # Different temporal windows for different scales
        if scale == 'local':
            self.window_size = 3
            self.stride = 1
        elif scale == 'regional': 
            self.window_size = 9
            self.stride = 3
        else:  # global
            self.window_size = 21
            self.stride = 7
            
        self.conv_encoder = nn.Sequential(
            nn.Conv1d(input_dim, 64, self.window_size, stride=self.stride, padding=self.window_size//2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, output_dim, 3, padding=1),
            nn.BatchNorm1d(output_dim),
            nn.ReLU()
        )
        
        # Scale-specific movement pattern recognition
        self.pattern_attention = nn.MultiheadAttention(output_dim, num_heads=4, batch_first=True)
        
    def forward(self, x):
        # x: [batch, seq_len, features]
        x_conv = x.transpose(1, 2)  # [batch, features, seq_len]
        encoded = self.conv_encoder(x_conv)  # [batch, output_dim, seq_len']
        encoded = encoded.transpose(1, 2)  # [batch, seq_len', output_dim]
        
        # Apply attention to capture scale-specific patterns
        attended, _ = self.pattern_attention(encoded, encoded, encoded)
        
        # Interpolate back to original sequence length if needed
        if attended.size(1) != x.size(1):
            attended = F.interpolate(
                attended.transpose(1, 2), 
                size=x.size(1), 
                mode='linear', 
                align_corners=False
            ).transpose(1, 2)
            
        return attended


class AdaptivePhysicsEngine(nn.Module):
    """Adaptive physics constraints that learn from data"""
    
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Learnable physics parameters
        self.max_velocity = nn.Parameter(torch.tensor(0.1))  # Learnable max velocity
        self.acceleration_factor = nn.Parameter(torch.tensor(0.05))  # Learnable acceleration
        self.momentum_decay = nn.Parameter(torch.tensor(0.9))  # Learnable momentum
        
        # Physics constraint networks
        self.velocity_network = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.Tanh(),
            nn.Linear(64, feature_dim)
        )
        
        self.acceleration_network = nn.Sequential(
            nn.Linear(feature_dim, 64), 
            nn.Tanh(),
            nn.Linear(64, feature_dim)
        )
        
    def forward(self, trajectory, movement_features):
        """Apply adaptive physics constraints"""
        batch_size, seq_len, coord_dim = trajectory.shape
        
        # Calculate velocities and accelerations
        if seq_len > 1:
            velocities = trajectory[:, 1:, :2] - trajectory[:, :-1, :2]  # Only lat/lon
            velocities = F.pad(velocities, (0, 0, 1, 0), value=0)  # Pad to match seq_len
        else:
            velocities = torch.zeros_like(trajectory[:, :, :2])
            
        # Apply learned velocity constraints
        velocity_features = self.velocity_network(movement_features)
        constrained_velocities = torch.tanh(velocity_features[:, :, :2]) * self.max_velocity
        
        # Apply acceleration constraints
        if seq_len > 2:
            accelerations = velocities[:, 1:] - velocities[:, :-1] 
            accelerations = F.pad(accelerations, (0, 0, 1, 0), value=0)
        else:
            accelerations = torch.zeros_like(velocities)
            
        acceleration_features = self.acceleration_network(movement_features)
        constrained_accelerations = torch.tanh(acceleration_features[:, :, :2]) * self.acceleration_factor
        
        # Combine physics features
        physics_features = torch.cat([
            constrained_velocities,
            constrained_accelerations,
            movement_features[:, :, 4:]  # Keep other features unchanged
        ], dim=-1)
        
        return physics_features


class ContextAwareAttention(nn.Module):
    """Context-aware attention mechanism"""
    
    def __init__(self, feature_dim, num_heads=8, context_dim=64):
        super().__init__()
        self.feature_dim = feature_dim
        self.context_dim = context_dim
        
        # Multi-scale attention
        self.local_attention = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True)
        self.regional_attention = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True)
        self.global_attention = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True)
        
        # Context integration
        self.context_projection = nn.Linear(context_dim, feature_dim) if context_dim else None
        
        # Adaptive weight learning
        self.attention_weights = nn.Sequential(
            nn.Linear(feature_dim * 3, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, local_features, regional_features, global_features, context=None):
        """Apply context-aware attention across scales"""
        
        # Apply attention at each scale
        local_attended, _ = self.local_attention(local_features, local_features, local_features)
        regional_attended, _ = self.regional_attention(regional_features, regional_features, regional_features)
        global_attended, _ = self.global_attention(global_features, global_features, global_features)
        
        # Concatenate for weight computation
        combined = torch.cat([local_attended, regional_attended, global_attended], dim=-1)
        
        # Learn adaptive weights for each scale
        weights = self.attention_weights(combined)  # [batch, seq_len, 3]
        
        # Weighted combination
        output = (weights[:, :, 0:1] * local_attended + 
                 weights[:, :, 1:2] * regional_attended + 
                 weights[:, :, 2:3] * global_attended)
        
        # Integrate context if provided
        if context is not None and self.context_projection is not None:
            context_features = self.context_projection(context)
            if context_features.dim() == 2:  # [batch, context_dim]
                context_features = context_features.unsqueeze(1).expand(-1, output.size(1), -1)
            output = output + context_features
            
        return output


class MovementModeDiscovery(nn.Module):
    """Discovers and adapts to different movement modes"""
    
    def __init__(self, feature_dim, num_modes=8):
        super().__init__()
        self.num_modes = num_modes
        self.feature_dim = feature_dim
        
        # Mode prototype learning
        self.mode_prototypes = nn.Parameter(torch.randn(num_modes, feature_dim))
        
        # Mode assignment network
        self.mode_assignment = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_modes),
            nn.Softmax(dim=-1)
        )
        
        # Mode-specific feature enhancement
        self.mode_enhancers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, feature_dim)
            ) for _ in range(num_modes)
        ])
        
    def forward(self, features):
        """Discover movement modes and enhance features"""
        batch_size, seq_len, feature_dim = features.shape
        
        # Assign features to movement modes
        mode_weights = self.mode_assignment(features)  # [batch, seq_len, num_modes]
        
        # Enhance features using mode-specific networks
        enhanced_features = torch.zeros_like(features)
        
        for mode_idx in range(self.num_modes):
            mode_enhanced = self.mode_enhancers[mode_idx](features)
            mode_weight = mode_weights[:, :, mode_idx:mode_idx+1]  # [batch, seq_len, 1]
            enhanced_features += mode_weight * mode_enhanced
            
        return enhanced_features, mode_weights


class GeographicKnowledgeModule(nn.Module):
    """Incorporates geographic knowledge and constraints"""
    
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Geographic distance encoding
        self.distance_encoder = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(), 
            nn.Linear(32, feature_dim)
        )
        
        # POI relationship modeling
        self.poi_relationship = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )
        
        # Geographic constraint learning
        self.geo_constraints = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.Tanh(),
            nn.Linear(64, feature_dim)
        )
        
    def forward(self, trajectory, features):
        """Apply geographic knowledge"""
        batch_size, seq_len, coord_dim = trajectory.shape
        
        # Calculate geographic distances
        if seq_len > 1:
            distances = torch.norm(
                trajectory[:, 1:, :2] - trajectory[:, :-1, :2], 
                dim=-1, keepdim=True
            )
            distances = F.pad(distances, (0, 0, 1, 0), value=0)
        else:
            distances = torch.zeros(batch_size, seq_len, 1, device=trajectory.device)
            
        # Encode distance information
        distance_features = self.distance_encoder(distances)
        
        # Model POI relationships
        poi_features = self.poi_relationship(features)
        
        # Apply geographic constraints
        geo_features = self.geo_constraints(features + distance_features + poi_features)
        
        return geo_features


class TrajectoryUncertaintyModule(nn.Module):
    """Models trajectory uncertainty for robust generation"""
    
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Aleatoric uncertainty (data noise)
        self.aleatoric_network = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, feature_dim),
            nn.Softplus()  # Ensure positive uncertainty
        )
        
        # Epistemic uncertainty (model uncertainty)
        self.epistemic_network = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, feature_dim),
            nn.Softplus()
        )
        
    def forward(self, features):
        """Compute uncertainty features"""
        aleatoric = self.aleatoric_network(features)
        epistemic = self.epistemic_network(features)
        return aleatoric + epistemic
        
    def predict_uncertainty(self, features):
        """Predict trajectory uncertainty"""
        return self.forward(features)


class AdaptiveFusionNetwork(nn.Module):
    """Intelligently fuses all components"""
    
    def __init__(self, local_dim, regional_dim, global_dim, physics_dim, 
                 context_dim, output_dim):
        super().__init__()
        
        total_input_dim = local_dim + regional_dim + global_dim + physics_dim + context_dim + context_dim + context_dim + context_dim  # 8 components
        
        # Projection to common dimension for attention
        self.common_dim = 256
        self.input_projection = nn.Linear(total_input_dim, self.common_dim)
        
        # Fusion network with attention
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=self.common_dim, 
            num_heads=8, 
            batch_first=True
        )
        
        self.fusion_network = nn.Sequential(
            nn.Linear(self.common_dim + 64, 512),  # +64 for time embedding
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, output_dim)
        )
        
    def forward(self, local_features, regional_features, global_features, 
                physics_features, context_features, mode_features, 
                geo_features, uncertainty_features, time_emb):
        """Fuse all components intelligently"""
        
        # Concatenate all features
        all_features = torch.cat([
            local_features, regional_features, global_features,
            physics_features, context_features, mode_features,
            geo_features, uncertainty_features
        ], dim=-1)
        
        # Project to common dimension
        projected_features = self.input_projection(all_features)
        
        # Apply self-attention for intelligent fusion
        fused_features, _ = self.fusion_attention(projected_features, projected_features, projected_features)
        
        # Add time embedding
        if time_emb.dim() == 2:  # [batch, time_dim]
            time_emb = time_emb.unsqueeze(1).expand(-1, fused_features.size(1), -1)
        fused_features = torch.cat([fused_features, time_emb], dim=-1)
        
        # Final fusion
        output = self.fusion_network(fused_features)
        
        return output


class EnhancedUNetBackbone(nn.Module):
    """Enhanced U-Net with residual connections and attention"""
    
    def __init__(self, input_dim, hidden_dim, time_dim):
        super().__init__()
        
        # Encoder
        self.encoder1 = ResidualBlock(input_dim + hidden_dim, 128)
        self.encoder2 = ResidualBlock(128, 256) 
        self.encoder3 = ResidualBlock(256, 512)
        
        # Middle
        self.middle = ResidualBlock(512, 512)
        
        # Decoder
        self.decoder3 = ResidualBlock(512 + 512, 256)
        self.decoder2 = ResidualBlock(256 + 256, 128)
        self.decoder1 = ResidualBlock(128 + 128, input_dim)
        
        # Time integration
        self.time_projections = nn.ModuleList([
            nn.Linear(time_dim, 128),
            nn.Linear(time_dim, 256),
            nn.Linear(time_dim, 512)
        ])
        
    def forward(self, x, features, time_emb):
        """Enhanced U-Net forward pass"""
        # Concatenate input with features
        x_input = torch.cat([x, features], dim=-1)
        
        # Encoder path
        e1 = self.encoder1(x_input)
        e1 = e1 + self.time_projections[0](time_emb).unsqueeze(1)
        
        e2 = self.encoder2(e1)
        e2 = e2 + self.time_projections[1](time_emb).unsqueeze(1)
        
        e3 = self.encoder3(e2)
        e3 = e3 + self.time_projections[2](time_emb).unsqueeze(1)
        
        # Middle
        m = self.middle(e3)
        
        # Decoder path with skip connections
        d3 = self.decoder3(torch.cat([m, e3], dim=-1))
        d2 = self.decoder2(torch.cat([d3, e2], dim=-1))
        d1 = self.decoder1(torch.cat([d2, e1], dim=-1))
        
        return d1


class ResidualBlock(nn.Module):
    """Residual block for enhanced U-Net"""
    
    def __init__(self, input_dim, output_dim):
        super().__init__()
        
        self.conv1 = nn.Conv1d(input_dim, output_dim, 3, padding=1)
        self.norm1 = nn.BatchNorm1d(output_dim)
        self.conv2 = nn.Conv1d(output_dim, output_dim, 3, padding=1)
        self.norm2 = nn.BatchNorm1d(output_dim)
        
        # Skip connection
        self.skip = nn.Conv1d(input_dim, output_dim, 1) if input_dim != output_dim else nn.Identity()
        
    def forward(self, x):
        # x: [batch, seq_len, features] -> [batch, features, seq_len]
        x = x.transpose(1, 2)
        
        residual = self.skip(x)
        
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = F.relu(out + residual)
        
        # Back to [batch, seq_len, features]
        return out.transpose(1, 2)


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embedding for diffusion"""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


# ============================================================================
# INTEGRATION AND SIMPLIFIED VARIANT FOR PRACTICAL USE
# ============================================================================

class APHIMD_Simplified_UNet(nn.Module):
    """
    Simplified version of APHIMD for immediate practical use
    Maintains key innovations while being more robust to train
    """
    
    def __init__(self, args):
        super(APHIMD_Simplified_UNet, self).__init__()
        self.args = args
        
        # Check if aphimd config exists, otherwise use defaults
        if not hasattr(args, 'aphimd'):
            # Create default aphimd config
            from types import SimpleNamespace
            args.aphimd = SimpleNamespace()
            args.aphimd.in_channels = 3  # Default input channels
            args.aphimd.movement_hidden_dim = 128
            args.aphimd.movement_dim = 64
            args.aphimd.movement_time_dim = 32
            args.aphimd.local_kernel_size = 3
            args.aphimd.global_kernel_size = 7
            args.aphimd.movement_attention_heads = 4
            args.aphimd.physics_hidden_dim = 32
            args.aphimd.movement_dropout = 0.1
            args.aphimd.unet_hidden_dim = 64
            args.aphimd.enable_physics_constraints = True
            args.aphimd.enable_uncertainty = False
            args.aphimd.enable_mode_discovery = False
        
        # Core dimensions - direct access from config
        self.in_channels = args.aphimd.in_channels
        self.hidden_dim = args.aphimd.movement_hidden_dim
        self.movement_dim = args.aphimd.movement_dim
        self.time_dim = args.aphimd.movement_time_dim
        
        # APHIMD specific parameters - direct access
        self.local_kernel_size = args.aphimd.local_kernel_size
        self.global_kernel_size = args.aphimd.global_kernel_size
        self.num_attention_heads = args.aphimd.movement_attention_heads
        self.physics_hidden_dim = args.aphimd.physics_hidden_dim
        self.dropout_rate = args.aphimd.movement_dropout
        self.unet_hidden_dim = args.aphimd.unet_hidden_dim
        
        # Feature flags - direct access
        self.enable_physics = args.aphimd.enable_physics_constraints
        self.enable_uncertainty = args.aphimd.enable_uncertainty
        self.enable_mode_discovery = args.aphimd.enable_mode_discovery
        
        # Simplified hierarchical encoding
        self.local_encoder = nn.Sequential(
            nn.Conv1d(self.in_channels, 32, self.local_kernel_size, padding=self.local_kernel_size//2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Conv1d(32, self.movement_dim, self.local_kernel_size, padding=self.local_kernel_size//2)
        )
        
        self.global_encoder = nn.Sequential(
            nn.Conv1d(self.in_channels, 32, self.global_kernel_size, padding=self.global_kernel_size//2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Conv1d(32, self.movement_dim, self.global_kernel_size, padding=self.global_kernel_size//2)
        )
        
        # Simplified physics constraints (optional)
        if self.enable_physics:
            self.physics_network = nn.Sequential(
                nn.Linear(self.movement_dim, self.physics_hidden_dim),
                nn.Tanh(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(self.physics_hidden_dim, self.movement_dim)
            )
        else:
            self.physics_network = nn.Identity()
        
        # Movement attention
        self.movement_attention = nn.MultiheadAttention(
            self.movement_dim, num_heads=self.num_attention_heads, batch_first=True, dropout=self.dropout_rate
        )
        
        # Time embedding
        self.time_encoder = nn.Sequential(
            nn.Linear(1, self.time_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.time_dim, self.movement_dim)
        )
        
        # Simple U-Net backbone
        unet_input_dim = self.in_channels + self.movement_dim
        
        self.encoder = nn.Sequential(
            nn.Conv1d(unet_input_dim, self.unet_hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Conv1d(self.unet_hidden_dim, self.hidden_dim, 3, padding=1),
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(self.hidden_dim, self.unet_hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.ConvTranspose1d(self.unet_hidden_dim, self.in_channels, 3, padding=1)
        )
        
    def forward(self, x, t):
        """Simplified forward pass"""
        batch_size, features, seq_len = x.shape  # x is [batch, channels, seq_len]
        
        # Time embedding
        t_emb = self.time_encoder(t.float().unsqueeze(-1))
        t_emb = t_emb.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Hierarchical encoding
        # x is already in [batch, channels, seq_len] format - no need to transpose
        local_features = self.local_encoder(x)  # [batch, movement_dim, seq_len]
        global_features = self.global_encoder(x)
        
        # Combine scales
        combined_features = (local_features + global_features).transpose(1, 2)  # [batch, seq_len, movement_dim]
        
        # Apply physics constraints (if enabled)
        if self.enable_physics:
            physics_features = self.physics_network(combined_features)
        else:
            physics_features = combined_features
        
        # Movement attention
        attended_features, _ = self.movement_attention(
            physics_features + t_emb, physics_features + t_emb, physics_features + t_emb
        )
        
        # U-Net processing
        # Convert x to [batch, seq_len, features] format for concatenation
        x_for_concat = x.transpose(1, 2)  # [batch, seq_len, features]
        unet_input = torch.cat([x_for_concat, attended_features], dim=-1)  # [batch, seq_len, in_channels + movement_dim]
        unet_input = unet_input.transpose(1, 2)  # [batch, channels, seq_len]
        
        encoded = self.encoder(unet_input)
        decoded = self.decoder(encoded)
        
        return decoded  # [batch, channels, seq_len] - keep same format as input
    

class SASGUNet(nn.Module):
    """
    SASG-UNet: Sparse Activity Spatial-Gated UNet for Trajectory Denoising
    
    A specialized denoising network that incorporates:
    1. Length-wise Hierarchical Blocks for multi-scale temporal patterns
    2. S²G (Spatial-Sparse-Gated) Attention for geographic awareness
    3. Sinusoidal time conditioning for diffusion
    
    Serves as denoising network ε_θ(x_t, t) for diffusion model.
    """
    
    def __init__(self, args):
        super(SASGUNet, self).__init__()
        self.args = args
        
        # Create default sasg config if not exists
        if not hasattr(args, 'sasg'):
            from types import SimpleNamespace
            args.sasg = SimpleNamespace()
            args.sasg.in_channels = 3  # (lat, lon, intensity)
            args.sasg.base_channels = 64
            args.sasg.time_embed_dim = 128
            args.sasg.num_encoder_blocks = 3
            args.sasg.channel_multipliers = [1, 2, 4]  # For each encoder block
            args.sasg.attention_heads = 4
            args.sasg.dropout = 0.1
            args.sasg.hierarchical_branches = 4
        
        # Core parameters
        self.in_channels = args.sasg.in_channels
        self.base_channels = args.sasg.base_channels
        self.time_embed_dim = args.sasg.time_embed_dim
        self.num_encoder_blocks = args.sasg.num_encoder_blocks
        self.channel_multipliers = args.sasg.channel_multipliers
        self.attention_heads = args.sasg.attention_heads
        self.dropout = args.sasg.dropout
        self.hierarchical_branches = args.sasg.hierarchical_branches
        
        # Step 2: Timestep Conditioning Module
        self.time_embedding = SinusoidalTimeEmbedding(self.time_embed_dim)
        self.time_projection = nn.Sequential(
            nn.Linear(self.time_embed_dim, self.time_embed_dim),
            nn.ReLU(),
            nn.Linear(self.time_embed_dim, self.time_embed_dim)
        )
        
        # Step 3: Encoder Path - Build encoder blocks
        self.encoder_blocks = nn.ModuleList()
        self.encoder_skip_convs = nn.ModuleList()  # For skip connections
        
        current_channels = self.in_channels
        
        for i in range(self.num_encoder_blocks):
            out_channels = self.base_channels * self.channel_multipliers[i]
            
            # Encoder block with hierarchical processing
            encoder_block = nn.ModuleDict({
                'stem_conv': nn.Conv1d(current_channels, out_channels, 3, padding=1),
                'hierarchical_block': LengthwiseHierarchicalBlock(
                    out_channels, out_channels, self.hierarchical_branches, self.dropout
                ),
                'norm': nn.LayerNorm(out_channels),
                'time_proj': nn.Linear(self.time_embed_dim, out_channels),
                'downsample': nn.MaxPool1d(2) if i < self.num_encoder_blocks - 1 else nn.Identity()
            })
            
            self.encoder_blocks.append(encoder_block)
            self.encoder_skip_convs.append(nn.Conv1d(out_channels, out_channels, 1))  # For skip processing
            current_channels = out_channels
        
        # Step 4: Bottleneck
        bottleneck_channels = self.base_channels * self.channel_multipliers[-1] * 2
        self.bottleneck = nn.ModuleDict({
            'hierarchical_block': LengthwiseHierarchicalBlock(
                current_channels, bottleneck_channels, self.hierarchical_branches, self.dropout
            ),
            'norm': nn.LayerNorm(bottleneck_channels),
            'time_proj': nn.Linear(self.time_embed_dim, bottleneck_channels)
        })
        
        # Step 5: Decoder Path - Build decoder blocks
        self.decoder_blocks = nn.ModuleList()
        self.s2g_attention_modules = nn.ModuleList()
        
        current_channels = bottleneck_channels
        
        for i in reversed(range(self.num_encoder_blocks)):
            skip_channels = self.base_channels * self.channel_multipliers[i]
            out_channels = skip_channels
            
            # S²G Attention for skip connections
            s2g_attention = S2GAttentionModule(
                skip_channels, self.attention_heads, self.dropout
            )
            self.s2g_attention_modules.append(s2g_attention)
            
            # Decoder block
            decoder_block = nn.ModuleDict({
                'upsample': nn.Upsample(scale_factor=2, mode='linear', align_corners=False) if i < self.num_encoder_blocks - 1 else nn.Identity(),
                'hierarchical_block': LengthwiseHierarchicalBlock(
                    current_channels + skip_channels, out_channels, self.hierarchical_branches, self.dropout
                ),
                'norm': nn.LayerNorm(out_channels),
                'time_proj': nn.Linear(self.time_embed_dim, out_channels)
            })
            
            self.decoder_blocks.append(decoder_block)
            current_channels = out_channels
        
        # Step 6: Final Output Layer
        self.final_conv = nn.Conv1d(current_channels, self.in_channels, 1)
        
    def forward(self, x, t):
        """
        Forward pass through SASG-UNet
        
        Args:
            x: [batch, channels, seq_len] - noisy trajectory
            t: [batch] - diffusion timestep
            
        Returns:
            noise_pred: [batch, channels, seq_len] - predicted noise
        """
        batch_size, channels, seq_len = x.shape
        
        # Step 2: Time embedding
        time_emb = self.time_embedding(t)  # [batch, time_embed_dim]
        time_emb = self.time_projection(time_emb)  # [batch, time_embed_dim]
        
        # Store original input for S²G attention
        original_input = x.clone()
        
        # Step 3: Encoder path
        encoder_features = []
        h = x
        
        for i, encoder_block in enumerate(self.encoder_blocks):
            # Stem convolution
            h = encoder_block['stem_conv'](h)  # [batch, channels, seq_len]
            
            # Hierarchical processing
            h = h.transpose(1, 2)  # [batch, seq_len, channels] for hierarchical block
            h = encoder_block['hierarchical_block'](h)
            h = encoder_block['norm'](h)
            
            # Add time embedding
            time_proj = encoder_block['time_proj'](time_emb)  # [batch, channels]
            h = h + time_proj.unsqueeze(1)  # Broadcast across seq_len
            
            h = F.relu(h)
            h = h.transpose(1, 2)  # Back to [batch, channels, seq_len]
            
            # Store for skip connection
            skip_features = self.encoder_skip_convs[i](h)
            encoder_features.append(skip_features)
            
            # Downsample
            h = encoder_block['downsample'](h)
        
        # Step 4: Bottleneck
        h = h.transpose(1, 2)  # [batch, seq_len, channels]
        h = self.bottleneck['hierarchical_block'](h)
        h = self.bottleneck['norm'](h)
        
        # Add time embedding
        time_proj = self.bottleneck['time_proj'](time_emb)
        h = h + time_proj.unsqueeze(1)
        h = F.relu(h)
        h = h.transpose(1, 2)  # [batch, channels, seq_len]
        
        # Step 5: Decoder path
        for i, (decoder_block, s2g_attention) in enumerate(zip(self.decoder_blocks, self.s2g_attention_modules)):
            # Upsample
            h = decoder_block['upsample'](h)
            
            # Get corresponding skip features
            skip_idx = len(encoder_features) - 1 - i
            skip_features = encoder_features[skip_idx]
            
            # Apply S²G attention to refine skip features
            # Downsample original input to match skip resolution
            current_seq_len = skip_features.size(-1)
            if current_seq_len != seq_len:
                downsampled_input = F.adaptive_avg_pool1d(original_input, current_seq_len)
            else:
                downsampled_input = original_input
            
            refined_skip = s2g_attention(skip_features, downsampled_input)
            
            # Concatenate upsampled features with refined skip features
            h = torch.cat([h, refined_skip], dim=1)
            
            # Hierarchical processing
            h = h.transpose(1, 2)  # [batch, seq_len, channels]
            h = decoder_block['hierarchical_block'](h)
            h = decoder_block['norm'](h)
            
            # Add time embedding
            time_proj = decoder_block['time_proj'](time_emb)
            h = h + time_proj.unsqueeze(1)
            h = F.relu(h)
            h = h.transpose(1, 2)  # [batch, channels, seq_len]
        
        # Step 6: Final output
        noise_pred = self.final_conv(h)
        
        return noise_pred


class LengthwiseHierarchicalBlock(nn.Module):
    """
    Length-wise Hierarchical Block for multi-scale temporal processing
    Processes sequence at multiple scales along the length dimension
    """
    
    def __init__(self, in_channels, out_channels, num_branches=4, dropout=0.1):
        super().__init__()
        self.num_branches = num_branches
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Create parallel branches for different scales
        self.branches = nn.ModuleList()
        
        for i in range(num_branches):
            if i == 0:
                # Branch 1: Original resolution
                branch = nn.Sequential(
                    nn.Conv1d(in_channels, out_channels // num_branches, 3, padding=1),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
            elif i == num_branches - 1:
                # Last branch: Global average pooling
                branch = nn.Sequential(
                    nn.AdaptiveAvgPool1d(1),
                    nn.Conv1d(in_channels, out_channels // num_branches, 1),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
            else:
                # Middle branches: Different pooling scales
                pool_size = 2 ** i
                branch = nn.Sequential(
                    nn.AvgPool1d(pool_size, stride=pool_size),
                    nn.Conv1d(in_channels, out_channels // num_branches, 3, padding=1),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
            
            self.branches.append(branch)
        
        # Fusion convolution
        self.fusion_conv = nn.Conv1d(out_channels, out_channels, 1)
        
    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, channels]
        Returns:
            output: [batch, seq_len, channels]
        """
        batch_size, seq_len, channels = x.shape
        x_conv = x.transpose(1, 2)  # [batch, channels, seq_len]
        
        branch_outputs = []
        
        for i, branch in enumerate(self.branches):
            branch_out = branch(x_conv)  # [batch, out_channels//num_branches, seq_len']
            
            # Upsample to original sequence length (except for global branch)
            if branch_out.size(-1) != seq_len:
                if i == self.num_branches - 1:  # Global branch
                    branch_out = branch_out.expand(-1, -1, seq_len)
                else:
                    branch_out = F.interpolate(branch_out, size=seq_len, mode='linear', align_corners=False)
            
            branch_outputs.append(branch_out)
        
        # Concatenate all branches
        concatenated = torch.cat(branch_outputs, dim=1)  # [batch, out_channels, seq_len]
        
        # Fusion
        fused = self.fusion_conv(concatenated)  # [batch, out_channels, seq_len]
        
        return fused.transpose(1, 2)  # [batch, seq_len, out_channels]


class S2GAttentionModule(nn.Module):
    """
    S²G (Spatial-Sparse-Gated) Attention Module
    Refines encoder features using intensity gating and spatial awareness
    """
    
    def __init__(self, feature_channels, num_heads=4, dropout=0.1):
        super().__init__()
        self.feature_channels = feature_channels
        self.num_heads = num_heads
        
        # Step 2: Intensity-Gated Pathway
        self.intensity_gate = nn.Sequential(
            nn.Conv1d(feature_channels, feature_channels // 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(feature_channels // 2, 1, 3, padding=1),
            nn.Sigmoid()
        )
        
        # Step 3: Spatially-Aware Attention
        self.spatial_bias_encoder = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, feature_channels),
            nn.Dropout(dropout)
        )
        
        # Standard self-attention components
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(feature_channels, feature_channels)
        self.k_proj = nn.Linear(feature_channels, feature_channels)
        self.v_proj = nn.Linear(feature_channels, feature_channels)
        
    def haversine_distance(self, coords):
        """
        Calculate Haversine distance between consecutive points
        Args:
            coords: [batch, 2, seq_len] - (lat, lon) coordinates
        Returns:
            distances: [batch, seq_len-1] - distances between consecutive points
        """
        lat1, lon1 = coords[:, 0, :-1], coords[:, 1, :-1]  # [batch, seq_len-1]
        lat2, lon2 = coords[:, 0, 1:], coords[:, 1, 1:]    # [batch, seq_len-1]
        
        # Convert to radians
        lat1, lon1, lat2, lon2 = map(torch.deg2rad, [lat1, lon1, lat2, lon2])
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = torch.sin(dlat/2)**2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon/2)**2
        c = 2 * torch.asin(torch.sqrt(torch.clamp(a, 0, 1)))
        
        # Earth radius in km
        R = 6371.0
        distances = R * c
        
        return distances
    
    def forward(self, encoder_features, noisy_input_segment):
        """
        Args:
            encoder_features: [batch, channels, seq_len] - features from encoder
            noisy_input_segment: [batch, 3, seq_len] - corresponding noisy trajectory segment
        Returns:
            refined_features: [batch, channels, seq_len] - refined features
        """
        batch_size, channels, seq_len = encoder_features.shape
        
        # Step 2: Intensity-Gated Pathway
        gate = self.intensity_gate(encoder_features)  # [batch, 1, seq_len]
        gated_features = encoder_features * gate  # [batch, channels, seq_len]
        
        # Step 3: Spatially-Aware Attention
        # Calculate local spatial bias using Haversine distance
        coords = noisy_input_segment[:, :2, :]  # [batch, 2, seq_len] (lat, lon)
        
        if seq_len > 1:
            distances = self.haversine_distance(coords)  # [batch, seq_len-1]
            # Pad to match sequence length
            distances = F.pad(distances, (1, 0), value=0)  # [batch, seq_len]
        else:
            distances = torch.zeros(batch_size, seq_len, device=encoder_features.device)
        
        # Encode spatial bias
        spatial_bias = self.spatial_bias_encoder(distances.unsqueeze(-1))  # [batch, seq_len, channels]
        
        # Prepare for attention
        gated_features_t = gated_features.transpose(1, 2)  # [batch, seq_len, channels]
        
        # Create Q, K, V
        Q = self.q_proj(gated_features_t)  # [batch, seq_len, channels]
        K = self.k_proj(gated_features_t)  # [batch, seq_len, channels]
        V = self.v_proj(gated_features_t)  # [batch, seq_len, channels]
        
        # Add spatial bias to values
        V_modified = V + spatial_bias  # [batch, seq_len, channels]
        
        # Apply attention
        attended_features, _ = self.attention(Q, K, V_modified)  # [batch, seq_len, channels]
        
        # Back to original format
        refined_features = attended_features.transpose(1, 2)  # [batch, channels, seq_len]
        
        return refined_features


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embedding for diffusion timesteps"""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, time):
        """
        Args:
            time: [batch] - timestep values
        Returns:
            embeddings: [batch, dim] - sinusoidal embeddings
        """
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        
        # Handle odd dimensions
        if self.dim % 2 == 1:
            embeddings = F.pad(embeddings, (0, 1), value=0)
            
        return embeddings


# Alias for compatibility with the design document name
SASG_UNet = SASGUNet
