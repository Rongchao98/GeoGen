# GeoGen Release Version

This is the release version of GeoGen - a two-stage trajectory generation model that creates realistic human mobility trajectories using a hierarchical approach.

## Overview

GeoGen employs a two-stage architecture:
- **Stage 1**: Generates coarse-grained synchronized trajectories using a diffusion model (SASG-UNet)
- **Stage 2**: Refines coarse trajectories into fine-grained asynchronous check-in sequences using a Transformer-based model

## Directory Structure

```
release/
├── train_s1.py          # Stage 1 training script
├── train_s2.py          # Stage 2 training script  
├── inference_s1.py      # Stage 1 inference script
├── inference_s2.py      # Stage 2 inference script
├── model/              # Model architectures
│   ├── generator.py    # SASG-UNet for Stage 1
│   ├── coarse2fine.py  # Transformer model for Stage 2
│   ├── diffusion.py    # Diffusion utilities
│   └── EMA.py         # Exponential Moving Average
├── utils/              # Utility functions
│   ├── IO_utils.py     # Data loading utilities
│   ├── eval_utils.py   # Evaluation metrics
│   ├── general_utils.py # General utilities
│   ├── logger.py       # Logging utilities
│   └── traj_utils.py   # Trajectory processing
└── config/             # Configuration files
    ├── stage1_config.yaml  # Stage 1 configuration
    └── stage2_config.yaml  # Stage 2 configuration
```

## Requirements

```bash
pip install torch numpy pandas matplotlib seaborn scikit-learn pyyaml pathlib
```

## Usage

### Stage 1 Training

Train the diffusion model for coarse trajectory generation:

```bash
python train_s1.py --config config/stage1_config.yaml
```

### Stage 1 Inference

Generate coarse trajectories using trained Stage 1 model:

```bash
python inference_s1.py \
    --config config/stage1_config.yaml \
    --model path/to/stage1_model.pt \
    --output_dir generated_data \
    --num_batches 50
```

### Stage 2 Training

Train the refinement model for fine-grained trajectory generation:

```bash
python train_s2.py --config config/stage2_config.yaml
```

### Stage 2 Inference

Convert coarse trajectories to fine-grained check-in sequences:

```bash
python inference_s2.py \
    --s2_checkpoint path/to/stage2_model.pt \
    --coarse_trajs path/to/stage1_output.json \
    --config config/stage2_config.yaml \
    --batch_size 16 \
    --temperature 1.0 \
    --output_dir inference_results
```

### End-to-End Pipeline

For complete trajectory generation pipeline:

1. Train Stage 1 model
2. Generate coarse trajectories using Stage 1
3. Train Stage 2 model 
4. Generate fine-grained trajectories using Stage 2

## Configuration

### Stage 1 Configuration (stage1_config.yaml)

Key parameters:
- `data.dataset`: Dataset name (NYC, GW, etc.)
- `data.interval`: Time interval in minutes (60)
- `data.duration`: Total duration in minutes (10080 = 1 week)
- `data.traj_length`: Sequence length (168 = 1 week hourly)
- `training.batch_size`: Training batch size
- `training.n_epochs`: Number of training epochs
- `diffusion.num_diffusion_timesteps`: Number of diffusion steps

### Stage 2 Configuration (stage2_config.yaml)

Key parameters:
- `s2_model.max_seq_len`: Maximum sequence length
- `s2_model.transformer_layers`: Number of transformer layers
- `s2_model.spatial_temp`: Temperature for spatial soft assignment
- `training.batch_size`: Training batch size
- `training.learning_rate`: Learning rate

## Data Format

### Input Data
- Training data: CSV files with columns [user_id, venue_id, lat, lon, timestamp]
- POI data: CSV files with POI information [poi_id, lat, lon, category]

### Output Data
- Stage 1: Synchronized trajectories (GPS coordinates + visit counts)
- Stage 2: Asynchronous check-in sequences [[poi_id, timestamp], ...]

## Model Architecture

### Stage 1: SASG-UNet
- Spatially-Aware Semantically-Guided U-Net with diffusion
- Input: Random noise tensor (batch_size, 3, sequence_length)
- Output: Synchronized trajectories with GPS coordinates and visit counts
- Loss: Main reconstruction + length preservation + temporal consistency

### Stage 2: Coarse2Fine Transformer
- Transformer-based sequence-to-sequence model
- Input: Coarse GPS trajectories from Stage 1
- Output: Fine-grained POI sequences with precise timestamps
- Components: POI embedding, spatial soft assignment, Time2Vec encoding

## Evaluation Metrics

The model is evaluated using Jensen-Shannon divergence on:
- Distance distribution
- Radius of gyration distribution  
- Start/end location distributions
- Time interval distributions
- Duration distributions
- Trajectory length distributions
- POI visit distributions

