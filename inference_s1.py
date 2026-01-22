"""
Stage 1 Synthetic Data Generation Script

This script loads a trained Stage 1 model and generates synthetic trajectory data
following the same logic as the testing phase in train_s1.py starting from line 184.
"""

import numpy as np
import torch
import datetime
import os
import argparse
from pathlib import Path

# Import required modules
from utils.eval_utils import TrajectoryEval
from utils.traj_utils import get_stage1_trajs_GeoGen_V1
from utils.general_utils import *
from utils.logger import Logger
from utils.IO_utils import read_FS_trajs, read_FS_POI_info, read_GW_POI_info
from model.generator import SASGUNet
from model.diffusion import *


def transform_s1_trajs_to_asyn_trajs(s1_trajs, interval=60, maintain_count=False):
    """
    Transform synchronous trajectory to asynchronous trajectory
    :param s1_trajs: synchronous trajectory [[[visit_count, lat, lon], ...], [[visit_count, lat, lon], ...]]
    :param interval: time interval between consecutive points
    :param maintain_count: whether to maintain the visit count or convert to binary
    :return: transformed asynchronous trajectory [[timestamp, lat, lon], ...]
    """
    asyn_trajs = []
    for traj in s1_trajs:
        asyn_traj = []
        for i, point in enumerate(traj):
            visit_count, lat, lon = point[0], point[1], point[2]
            timestamp = i * interval
            if maintain_count:
                # If maintain_count is True, use the visit_count directly
                visit_count = int(visit_count)
            else:
                visit_count = 1 if visit_count > 0.8 else 0

            for _ in range(visit_count):
                asyn_traj.append([timestamp, lat, lon])

        asyn_trajs.append(np.array(asyn_traj))
    return asyn_trajs


def generate_synthetic_data(config, model_path, output_dir=None, num_batches=None):
    """
    Generate synthetic trajectory data using a trained Stage 1 model
    
    Args:
        config: Configuration object loaded from YAML/JSON
        model_path: Path to the trained model (.pt file)
        output_dir: Directory to save generated data (optional)
        num_batches: Number of batches to generate (optional, uses config if not provided)
    
    Returns:
        Dictionary containing generated trajectories in different formats
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize model
    unet = SASGUNet(config).to(device)
    
    # Load trained model weights
    print(f"Loading model from: {model_path}")
    unet.load_state_dict(torch.load(model_path, map_location=device))
    unet.eval()  # Set to evaluation mode
    
    # Load data to get normalization parameters
    if config.data.dataset.startswith('GW'):
        from utils.IO_utils import read_GW_trajs
        sampled_trajs = read_GW_trajs(config.data.traj_path_train)
        trajs_test = read_GW_trajs(config.data.traj_path_test)
        pois, cats = read_GW_POI_info(config.data.traj_path_full)
    else:
        sampled_trajs = read_FS_trajs(config.data.traj_path_train)
        trajs_test = read_FS_trajs(config.data.traj_path_test)
        pois, cats = read_FS_POI_info(config.data.traj_path_full)

    # Get normalization parameters from training data
    s1_syn_trajs_train, s1_delta_trajs_train, lat_mean, lat_std, lon_mean, lon_std, count_mean, count_std = get_stage1_trajs_GeoGen_V1(
        sampled_trajs,
        interval=config.data.interval,
        duration=config.data.duration,
        padding=config.data.padding,
        normalize=True
    )
    
    # Set up diffusion parameters
    n_steps = config.diffusion.num_diffusion_timesteps
    beta = torch.linspace(config.diffusion.beta_start,
                          config.diffusion.beta_end, n_steps).to(device)
    alpha = 1. - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    
    # Generation parameters
    num_gen_batches = num_batches if num_batches is not None else config.testing.num_batch
    batch_size = config.testing.batch_size
    
    print(f"Generating {num_gen_batches} batches of {batch_size} trajectories each...")
    
    # Generate synthetic trajectories
    all_sampled_trajs = []  # Collect all synchronized trajectories
    syn_s1_res = []  # Collect all asynchronous trajectories
    
    skip = n_steps // config.testing.timestamp
    seq = range(0, n_steps, skip)
    
    for batch_idx in range(num_gen_batches):
        print(f"Generating batch {batch_idx + 1}/{num_gen_batches}")
        
        # Initialize random noise
        x = torch.randn(batch_size, config.model.in_channels,
                       config.data.traj_length).to(device)
        
        ims = []
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        
        # Reverse diffusion process
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(device)
            next_t = (torch.ones(n) * j).to(device)
            
            with torch.no_grad():
                pred = unet(x, t)
                if config.model.predict == 'noise':
                    x = p_xt_from_noise(x, pred, t, next_t, beta,
                                       device, eta=0.0)
                elif config.model.predict == 'x0':
                    x = p_xt_from_x0(x, pred, t, next_t, beta, device,
                                    eta=0.0)
                if i % 10 == 0:
                    ims.append(x.cpu().squeeze(0))
        
        # Get final generated trajectories
        sampled_trajs = ims[-1].cpu().numpy()
        sampled_trajs = np.swapaxes(sampled_trajs, 1, 2)
        
        # Denormalize the trajectories
        sampled_trajs[:, :, 1] = sampled_trajs[:, :, 1] * lat_std + lat_mean
        sampled_trajs[:, :, 2] = sampled_trajs[:, :, 2] * lon_std + lon_mean
        sampled_trajs[:, :, 0] = sampled_trajs[:, :, 0] * count_std + count_mean
        
        # Clip count values to be non-negative
        sampled_trajs[:, :, 0] = np.clip(sampled_trajs[:, :, 0], 0, None)
        
        # Collect synchronized trajectories
        all_sampled_trajs.append(sampled_trajs)
        
        # Convert to asynchronous trajectories
        asyn_trajs = transform_s1_trajs_to_asyn_trajs(sampled_trajs)
        syn_s1_res.extend(asyn_trajs)
    
    # Concatenate all synchronized trajectories
    all_sync_trajs = np.concatenate(all_sampled_trajs, axis=0)
    
    print(f"Generated {all_sync_trajs.shape[0]} synchronized trajectories")
    print(f"Generated {len(syn_s1_res)} asynchronous trajectories")
    
    # Save generated data
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if output_dir is None:
        output_dir = Path("generated_data") / f"s1_generation_{timestamp}"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save synchronized trajectories (raw generated samples)
    sync_trajs_path = output_dir / f"sync_trajs_{timestamp}.npy"
    np.save(sync_trajs_path, all_sync_trajs)
    print(f"Saved synchronized trajectories to: {sync_trajs_path}")
    
    # Save asynchronous trajectories as JSON
    import json
    asyn_trajs_path = output_dir / f"asyn_trajs_{timestamp}.json"
    # Convert numpy arrays to lists for JSON serialization
    asyn_trajs_serializable = [traj.tolist() for traj in syn_s1_res]
    with open(asyn_trajs_path, 'w') as f:
        json.dump({
            "trajectories": asyn_trajs_serializable,
            "metadata": {
                "num_trajectories": len(asyn_trajs_serializable),
                "generation_timestamp": timestamp,
                "format": "[[timestamp, lat, lon], ...]"
            }
        }, f, indent=2)
    print(f"Saved asynchronous trajectories to: {asyn_trajs_path}")
    
    # Save generation metadata
    metadata = {
        'timestamp': timestamp,
        'model_path': str(model_path),
        'device': str(device),
        'num_batches': num_gen_batches,
        'batch_size': batch_size,
        'total_sync_trajectories': all_sync_trajs.shape[0],
        'total_asyn_trajectories': len(syn_s1_res),
        'normalization_params': {
            'lat_mean': float(lat_mean),
            'lat_std': float(lat_std),
            'lon_mean': float(lon_mean),
            'lon_std': float(lon_std),
            'count_mean': float(count_mean),
            'count_std': float(count_std)
        }
    }
    
    metadata_path = output_dir / f"generation_metadata_{timestamp}.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved generation metadata to: {metadata_path}")
    
    print(f"\nGeneration complete! All files saved to: {output_dir}")
    
    return {
        'synchronized_trajectories': all_sync_trajs,
        'asynchronous_trajectories': syn_s1_res,
        'output_directory': output_dir,
        'metadata': metadata
    }


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic trajectories using trained Stage 1 model')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to the config file used for training')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the trained model (.pt file)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for generated data (optional)')
    parser.add_argument('--num_batches', type=int, default=None,
                        help='Number of batches to generate (optional, uses config if not provided)')
    
    args = parser.parse_args()
    
    # Load configuration
    print(f"Loading configuration from: {args.config}")
    config = load_config_from_yaml(args.config) if args.config.endswith('.yaml') else load_config_from_json(args.config)
    
    # Check if model file exists
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model file not found: {args.model}")
    
    # Generate synthetic data
    results = generate_synthetic_data(
        config=config,
        model_path=args.model,
        output_dir=args.output_dir,
        num_batches=args.num_batches
    )
    
    print(f"\nGeneration completed successfully!")
    print(f"Generated {results['synchronized_trajectories'].shape[0]} synchronized trajectories")
    print(f"Generated {len(results['asynchronous_trajectories'])} asynchronous trajectories")
    print(f"Output directory: {results['output_directory']}")


if __name__ == "__main__":
    main()
