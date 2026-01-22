#!/usr/bin/env python3
"""
Simplified Stage 2 Inference Script

This script takes generated coarse-grained trajectories (from Stage 1) and converts them
to fine-grained check-in sequences using a trained Stage 2 model.

Usage:
    python inference_s2.py --s2_checkpoint path/to/stage2_model.pt --coarse_trajs path/to/stage1_output.json --config config/s2_NYC.yaml
"""

import numpy as np
import datetime
import os
import json
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence as torch_pad_sequence

# Project imports
from utils.eval_utils import TrajectoryEval
from utils.traj_utils import *
from utils.general_utils import *
from utils.logger import Logger
from utils.IO_utils import read_FS_trajs, read_FS_POI_info, read_GW_POI_info, read_GW_trajs
from model.coarse2fine import Coarse2FineNet


class SimpleInferenceDataset(Dataset):
    """Simple dataset for Stage 2 inference"""

    def __init__(self, coarse_gps, coarse_timestamps, coarse_lengths):
        self.coarse_gps = coarse_gps
        self.coarse_timestamps = coarse_timestamps
        self.coarse_lengths = coarse_lengths

    def __len__(self):
        return len(self.coarse_gps)

    def __getitem__(self, idx):
        return (torch.FloatTensor(self.coarse_gps[idx]),
                torch.FloatTensor(self.coarse_timestamps[idx]).reshape(-1, 1),
                self.coarse_lengths[idx])


def collate_simple_batch(batch):
    """Custom collate function for simple inference batches"""
    coarse_gps, coarse_timestamps, coarse_lengths = zip(*batch)
    
    coarse_lengths = torch.LongTensor(coarse_lengths)
    padded_coarse_gps = torch_pad_sequence([x for x in coarse_gps], batch_first=True, padding_value=0)
    padded_coarse_timestamps = torch_pad_sequence([x for x in coarse_timestamps], batch_first=True, padding_value=0)
    
    return padded_coarse_gps, padded_coarse_timestamps, coarse_lengths


def load_stage2_model(checkpoint_path, config, poi_locs, poi_freq, poi_cat, device):
    """Load Stage 2 model from checkpoint - simplified version"""
    print(f"Loading Stage 2 model from: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract model state dict
    model_state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    
    # Initialize model
    model = Coarse2FineNet(config, poi_locs, poi_freq, poi_cat)
    
    # Load state dict
    try:
        model.load_state_dict(model_state_dict, strict=True)
    except RuntimeError:
        # Handle case where encoder/decoder need to be created first
        model = model.to(device)
        model._compute_poi_embedding_table()
        model.load_state_dict(model_state_dict, strict=False)
    
    model = model.to(device)
    if model.encoder is None or model.decoder is None:
        model._compute_poi_embedding_table()
    model.eval()
    
    epoch = checkpoint.get('epoch', 'unknown')
    print(f"Stage 2 model loaded from epoch {epoch}")
    
    return model


def load_coarse_trajectories_json(file_path):
    """Load coarse trajectories from JSON file (Stage 1 output)"""
    print(f"Loading coarse trajectories from: {file_path}")
    
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # Handle different JSON formats
    if isinstance(data, dict):
        if "trajectories" in data:
            trajs = data["trajectories"]
        else:
            trajs = list(data.values())[0]  # Take first value if it's a dict
    else:
        trajs = data  # Assume it's already a list
    
    # Convert from [timestamp, lat, lon] to [lat, lon, timestamp] format
    converted_trajs = []
    for traj in trajs:
        if len(traj) > 0:
            converted_traj = [[point[1], point[2], point[0]] for point in traj]
            converted_trajs.append(converted_traj)
    
    print(f"Loaded {len(converted_trajs)} trajectories")
    return converted_trajs


def prepare_stage2_input(trajs, config, normalization_params=None):
    """Prepare Stage 1 trajectories for Stage 2 input"""
    print("Preparing Stage 2 input data...")
    
    coarse_gps_list = []
    coarse_timestamps_list = []
    coarse_lengths_list = []
    
    # Calculate normalization parameters if not provided
    if normalization_params is None:
        all_lats = []
        all_lons = []
        for traj in trajs:
            for point in traj:
                all_lats.append(point[0])
                all_lons.append(point[1])
        
        lat_mean, lat_std = np.mean(all_lats), np.std(all_lats)
        lon_mean, lon_std = np.mean(all_lons), np.std(all_lons)
        print(f"Calculated normalization: lat_mean={lat_mean:.6f}, lat_std={lat_std:.6f}")
        print(f"                        lon_mean={lon_mean:.6f}, lon_std={lon_std:.6f}")
    else:
        lat_mean = normalization_params['lat_mean']
        lat_std = normalization_params['lat_std']
        lon_mean = normalization_params['lon_mean']
        lon_std = normalization_params['lon_std']
        print("Using provided normalization parameters")
    
    for traj in trajs:
        # Extract GPS coordinates (lat, lon)
        gps_coords = np.array([[point[0], point[1]] for point in traj])
        
        # Generate timestamps based on interval (convert from seconds to minutes)
        timestamps = np.array([point[2] / config.data.duration for point in traj])  # Convert to minutes
        
        # Normalize GPS coordinates
        gps_coords[:, 0] = (gps_coords[:, 0] - lat_mean) / lat_std
        gps_coords[:, 1] = (gps_coords[:, 1] - lon_mean) / lon_std
        
        coarse_gps_list.append(gps_coords)
        coarse_timestamps_list.append(timestamps)
        coarse_lengths_list.append(len(traj))
    
    print(f"Prepared {len(coarse_gps_list)} trajectories for Stage 2")
    return coarse_gps_list, coarse_timestamps_list, coarse_lengths_list, {
        'lat_mean': lat_mean, 'lat_std': lat_std, 'lon_mean': lon_mean, 'lon_std': lon_std
    }


def generate_stage2_trajectories(model, coarse_gps, coarse_timestamps, coarse_lengths, device, config, temperature=1.0, batch_size=16):
    """Generate fine-grained trajectories using Stage 2 model"""
    print(f"Generating Stage 2 trajectories with temperature={temperature}")
    
    # Create dataset and dataloader
    dataset = SimpleInferenceDataset(coarse_gps, coarse_timestamps, coarse_lengths)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_simple_batch)
    
    generated_trajs = []
    
    model.eval()
    with torch.no_grad():
        for batch_idx, (c_gps, c_t, c_len) in enumerate(dataloader):
            c_gps = c_gps.to(device)
            c_t = c_t.to(device)
            c_len = c_len.to(device)
            
            # Generate fine-grained trajectories
            all_pois, all_times = model.inference(c_gps, c_t, coarse_lengths=c_len, temperature=temperature)
            
            # Convert to list format
            for poi_seq, times in zip(all_pois, all_times):
                if len(poi_seq) > 0 and len(times) > 0:
                    traj = [[int(poi), float(time)] for poi, time in zip(poi_seq, times)]
                    generated_trajs.append(traj)
            
            if batch_idx % 10 == 0:
                print(f"Processed batch {batch_idx + 1}/{len(dataloader)}")
    
    print(f"Generated {len(generated_trajs)} fine-grained trajectories")
    return generated_trajs


def save_results(trajectories, output_dir, timestamp):
    """Save generated trajectories"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as JSON
    json_file = output_dir / f"stage2_trajectories_{timestamp}.json"
    with open(json_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "num_trajectories": len(trajectories),
            "trajectories": trajectories
        }, f, indent=2)
    print(f"Saved trajectories (JSON): {json_file}")
    
    # Save as CSV
    csv_file = output_dir / f"stage2_trajectories_{timestamp}.csv"
    with open(csv_file, 'w') as f:
        f.write("traj_id,poi_id,timestamp\n")
        for traj_id, traj in enumerate(trajectories):
            for poi_id, timestamp in traj:
                f.write(f"{traj_id},{poi_id},{timestamp}\n")
    print(f"Saved trajectories (CSV): {csv_file}")


def main():
    parser = argparse.ArgumentParser(description='Stage 2 Inference for GeoGen')
    parser.add_argument('--s2_checkpoint', type=str, required=True,
                        help='Path to Stage 2 model checkpoint')
    parser.add_argument('--coarse_trajs', type=str, required=True,
                        help='Path to coarse trajectories JSON file (Stage 1 output)')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to configuration file')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for inference')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Temperature for sampling diversity')
    parser.add_argument('--output_dir', type=str, default='inference_s2_results',
                        help='Output directory')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load config
    config = load_config_from_yaml(args.config) if args.config.endswith('.yaml') else load_config_from_json(args.config)
    
    # Load POI information
    if config.data.dataset.startswith('GW'):
        pois, cats = read_GW_POI_info(config.data.traj_path_full)
    else:
        pois, cats = read_FS_POI_info(config.data.traj_path_full)
    
    num_poi = len(pois)
    print(f"Number of POIs: {num_poi}")
    
    # Load coarse trajectories
    coarse_trajs = load_coarse_trajectories_json(args.coarse_trajs)
    
    # Prepare Stage 2 input
    coarse_gps, coarse_timestamps, coarse_lengths, norm_params = prepare_stage2_input(
        coarse_trajs, config
    )
    
    # Calculate center coordinates
    all_lats = [lat for traj in coarse_trajs for point in traj for lat in [point[0]]]
    all_lons = [lon for traj in coarse_trajs for point in traj for lon in [point[1]]]
    center_lat, center_lon = np.mean(all_lats), np.mean(all_lons)
    print(f"Center coordinates: {center_lat:.6f}, {center_lon:.6f}")
    
    # Prepare POI data
    poi_locs = [[center_lat, center_lon]] + [[poi[0], poi[1]] for poi in pois.values()] if config.data.dataset.startswith('GW') else [[poi[1], poi[2]] for poi in pois.values()]
    poi_locs = torch.tensor(poi_locs, dtype=torch.float32)
    
    # Normalize POI locations
    poi_locs[:, 0] = (poi_locs[:, 0] - norm_params['lat_mean']) / norm_params['lat_std']
    poi_locs[:, 1] = (poi_locs[:, 1] - norm_params['lon_mean']) / norm_params['lon_std']
    
    # Create POI frequency tensor
    freq_dim = int(config.data.duration / config.data.interval)
    poi_freq = torch.ones((num_poi+1, freq_dim), dtype=torch.float32) / freq_dim
    
    # POI categories
    poi_cat = torch.tensor([0] + [int(poi[0]) for poi in pois.values()], dtype=torch.long) if cats else None
    
    # Load Stage 2 model
    s2_model = load_stage2_model(args.s2_checkpoint, config, poi_locs, poi_freq, poi_cat, device)
    
    # Generate Stage 2 trajectories
    stage2_trajs = generate_stage2_trajectories(
        s2_model, coarse_gps, coarse_timestamps, coarse_lengths, 
        device, config, args.temperature, args.batch_size
    )
    
    # Save results
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_results(stage2_trajs, args.output_dir, timestamp)
    
    print(f"\nGeneration completed!")
    print(f"Generated {len(stage2_trajs)} fine-grained trajectories")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
