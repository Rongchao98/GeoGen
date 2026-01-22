import numpy as np
import datetime
import os
import json
from torch.utils.data import Dataset, DataLoader
from utils.eval_utils import TrajectoryEval
from utils.traj_utils import *
from utils.general_utils import *
from utils.logger import Logger, log_info
from utils.IO_utils import read_FS_trajs, read_FS_POI_info, read_GW_POI_info, read_GW_trajs
from model.coarse2fine import Coarse2FineNet
from pathlib import Path
import shutil
import argparse
import torch
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence as torch_pad_sequence

def get_eval_scores(S1, S2):
    scores = [(s2 - s1) / (s1 + 1e-8) for s1 in S1 for s2 in S2]  # Add small epsilon to prevent division by zero
    return np.mean(scores), np.std(scores)

def transform_s1_trajs_to_asyn_trajs(s1_trajs, interval=60, maintain_count=True):
    """
    :param s1_trajs: synchronous trajectory [[[visit_count, lat, lon], ...], [[visit_count, lat, lon], ...]]
    :return: transformed asynchronous trajectory [[timestamp, lat, lon], ...]
    """
    asyn_trajs = []
    for traj in s1_trajs:
        asyn_traj = []
        for i, point in enumerate(traj):
            visit_count, lat, lon = point[0], point[1], point[2]
            timestamp = i * interval
            visit_count = int(visit_count) if maintain_count else 1

            for _ in range(visit_count):
                asyn_traj.append([timestamp, lat, lon])

        asyn_trajs.append(np.array(asyn_traj))
    return asyn_trajs

class TrajectoryDataset(Dataset):
    """Custom dataset for trajectory data that supports length-based sorting"""

    def __init__(self, coarse_gps, coarse_timestamps, target_poi, target_gps, target_timestamps,
                 coarse_lengths, target_lengths):
        self.coarse_gps = coarse_gps
        self.coarse_timestamps = coarse_timestamps
        self.target_poi = target_poi
        self.target_gps = target_gps
        self.target_timestamps = target_timestamps
        self.coarse_lengths = coarse_lengths
        self.target_lengths = target_lengths
        self.indices = list(range(len(coarse_gps)))

    def __len__(self):
        return len(self.coarse_gps)

    def __getitem__(self, idx):
        return (torch.FloatTensor(self.coarse_gps[idx]),
                torch.FloatTensor(self.coarse_timestamps[idx]).reshape(-1, 1),
                torch.LongTensor(self.target_poi[idx]),
                torch.FloatTensor(self.target_gps[idx]),
                torch.FloatTensor(self.target_timestamps[idx]).reshape(-1, 1),
                self.coarse_lengths[idx],
                self.target_lengths[idx])

    def sort_by_length(self):
        """Sort dataset by target sequence length for more efficient batching"""
        # Sort by target length (primary) and coarse length (secondary)
        sorted_indices = sorted(self.indices,
                               key=lambda i: (self.target_lengths[i], self.coarse_lengths[i]),
                               reverse=True)

        self.indices = sorted_indices
        return self

def collate_trajectories(batch):
    """Custom collate function for trajectory batches with variable lengths"""
    # Separate batch elements
    coarse_gps, coarse_timestamps, target_poi, target_gps, target_timestamps, coarse_lengths, target_lengths = zip(
        *batch)

    # Convert lengths to tensors
    coarse_lengths = torch.LongTensor(coarse_lengths)
    target_lengths = torch.LongTensor(target_lengths)

    # Pad sequences
    padded_coarse_gps = torch_pad_sequence([torch.FloatTensor(x) for x in coarse_gps],
                                           batch_first=True, padding_value=0)
    padded_coarse_timestamps = torch_pad_sequence([x for x in coarse_timestamps],
                                                  batch_first=True, padding_value=0)
    padded_target_poi = torch_pad_sequence([torch.LongTensor(x) for x in target_poi],
                                           batch_first=True, padding_value=0)
    padded_target_gps = torch_pad_sequence([torch.FloatTensor(x) for x in target_gps],
                                           batch_first=True, padding_value=0)
    padded_target_timestamps = torch_pad_sequence([x for x in target_timestamps],
                                                  batch_first=True, padding_value=0)

    return (padded_coarse_gps, padded_coarse_timestamps, padded_target_poi,
            padded_target_gps, padded_target_timestamps, coarse_lengths, target_lengths)

def main(config, logger, exp_dir, timestamp):
    # Enhanced CUDA device detection and setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
        
        # Set memory growth to avoid OOM
        torch.cuda.empty_cache()
        
        # Enable optimizations for deployment
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    else:
        device = torch.device('cpu')
        logger.warning("CUDA not available. Using CPU")

    if config.data.dataset.startswith('GW'):
        sampled_trajs = read_GW_trajs(config.data.traj_path_train)
        trajs_test = read_GW_trajs(config.data.traj_path_test)
        pois, cats = read_GW_POI_info(config.data.traj_path_full)
    else:
        sampled_trajs = read_FS_trajs(config.data.traj_path_train)
        trajs_test = read_FS_trajs(config.data.traj_path_test)
        pois, cats = read_FS_POI_info(config.data.traj_path_full)

    lat_mean, lat_std, lon_mean, lon_std = get_lat_lon_mean_std(sampled_trajs)

    # Get stage two data for training
    coarse_gps, coarse_timestamp, target_poi, target_gps, target_timestamp, coarse_lengths, target_lengths = get_stage_two_trajs_GeoGen_V1(
        sampled_trajs,
        interval=config.data.interval,
        duration=config.data.duration,
        normalize=True,
        lat_mean=lat_mean,
        lat_std=lat_std,
        lon_mean=lon_mean,
        lon_std=lon_std
    )
    
    # Get stage two data for testing
    coarse_gps_test, coarse_timestamp_test, target_poi_test, target_gps_test, target_timestamp_test, coarse_lengths_test, target_lengths_test = get_stage_two_trajs_GeoGen_V1(
        trajs_test,
        interval=config.data.interval,
        duration=config.data.duration,
        normalize=False,
    )
    
    # Extract POI information
    num_poi = len(pois)
    logger.info(f"Number of POIs: {num_poi}")
    
    # Prepare POI tensors for the model
    center_lat, center_lon = get_center_coordinate_from_trajs(sampled_trajs)
    if config.data.dataset.startswith('GW'):
        # For GW dataset, POI locations are already in lat/lon format
        poi_locs = [[center_lat, center_lon]] + [[poi[0], poi[1]] for poi in pois.values()]
    else:
        # For FS dataset, POI locations are in lat/lon format
        # pois = {poi_id: [category_id, latitude, longitude]}
        poi_locs = [[center_lat, center_lon]] + [[poi[1], poi[2]] for poi in pois.values()]

    poi_locs = torch.tensor(poi_locs, dtype=torch.float32)
    
    # Normalize POI locations using the same parameters as trajectory data
    poi_locs[:, 0] = (poi_locs[:, 0] - lat_mean) / lat_std  # Normalize latitudes
    poi_locs[:, 1] = (poi_locs[:, 1] - lon_mean) / lon_std  # Normalize longitudes

    # Create POI frequency tensor - using visit counts from training data
    freq_dim = int(config.data.duration / config.data.interval)
    poi_freq = torch.zeros((num_poi+1, freq_dim), dtype=torch.float32)
    
    # Count POI visits by hour
    for traj_idx, traj_pois in enumerate(target_poi):
        for i, poi_id in enumerate(traj_pois):
            time = target_timestamp[traj_idx][i]
            hour_bucket = int((time + config.data.interval) //  config.data.interval - 1)
            poi_freq[poi_id, hour_bucket] += 1
            
    # Normalize frequencies
    poi_freq = poi_freq / (poi_freq.sum(dim=1, keepdim=True) + 1e-10)
    
    # Prepare POI categories
    poi_cat = torch.tensor([0] + [poi[0] for poi in pois.values()], dtype=torch.long) if cats else None
    
    # Initialize Coarse2FineNet model directly with config
    logger.info("Initializing Coarse2FineNet model")
    
    # Initialize model on CPU first, then move everything to device
    model = Coarse2FineNet(config, poi_locs, poi_freq, poi_cat)
    
    # Move model to device
    model = model.to(device)
    
    # Initialize POI embedding table after device transfer
    model._compute_poi_embedding_table()
    
    # Log model parameters for memory tracking
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")

    # Create custom datasets with length-based sorting
    train_dataset = TrajectoryDataset(
        coarse_gps, coarse_timestamp, target_poi, target_gps, target_timestamp,
        coarse_lengths, target_lengths
    ).sort_by_length()  # Sort by length for efficient batching

    # Create dataloaders with custom collate function for efficient padding
    # Use non_blocking for faster GPU transfer when using CUDA
    pin_memory_flag = torch.cuda.is_available()
    num_workers = 4 if not torch.cuda.is_available() else min(4, os.cpu_count())
    
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=config.training.batch_size,
        shuffle=False,  # Already sorted by length
        num_workers=num_workers,
        collate_fn=collate_trajectories,
        pin_memory=pin_memory_flag,  # Enable pin_memory only when using CUDA
        persistent_workers=True if num_workers > 0 else False
    )
    
    # Set up optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=config.training.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # new filefold for save model pt
    model_save_dir = exp_dir / 'models' / (timestamp + '/')
    if not os.path.exists(model_save_dir):
        os.makedirs(model_save_dir)

    # Training loop
    logger.info("Starting stage 2 training")
    best_loss = float('inf')
    
    # Initialize tracking for all epoch results
    epoch_results = []
    
    for epoch in range(1, config.training.n_epochs + 1):
        logger.info(f"Epoch {epoch}/{config.training.n_epochs}")
        
        # Training
        model.train()
        train_losses = []
        poi_losses = []
        time_losses = []
        spatial_losses = []

        # Evaluation
        if epoch % config.training.test_freq == 0:
            logger.info("<----Test: Epoch-{}---->".format(epoch))
            model.eval()
            
            # Prepare reference test trajectories for evaluation
            # Convert test data to asynchronous checkin format: [[poi_id, timestamp], ...]
            ori_test_trajs = []
            for traj_idx in range(len(target_poi_test)):
                traj = []
                poi_seq = target_poi_test[traj_idx]
                time_seq = target_timestamp_test[traj_idx]
                actual_len = target_lengths_test[traj_idx]
                
                for i in range(actual_len):
                    if poi_seq[i] > 0:  # Skip padding (POI 0)
                        traj.append([poi_seq[i], time_seq[i]])
                
                if len(traj) > 0:  # Only add non-empty trajectories
                    ori_test_trajs.append(traj)
            
            # Generate synthetic trajectories using model inference
            syn_s2_trajs = []
            eval_batch_size = min(config.testing.batch_size if hasattr(config.testing, 'batch_size') else 16, 
                                len(train_dataset))
            num_eval_batches = config.testing.num_batch if hasattr(config.testing, 'num_batch') else 10

            with torch.no_grad():
                for i in range(num_eval_batches):
                    # Randomly sample a batch from training data
                    idx = np.random.choice(len(train_dataset), eval_batch_size, replace=True)
                    batch = [train_dataset[j] for j in idx]
                    c_gps, c_t, _, _, _, c_len, _ = collate_trajectories(batch)
                    
                    # Use non_blocking transfer for better performance
                    c_gps = c_gps.to(device, non_blocking=True)
                    c_t = c_t.to(device, non_blocking=True)
                    c_len = c_len.to(device, non_blocking=True)
                    
                    # Run inference to generate POI sequences and times
                    all_pois, all_times = model.inference(c_gps, c_t, coarse_lengths=c_len)
                    
                    # Convert model outputs to asynchronous trajectory format
                    for poi_seq, times in zip(all_pois, all_times):
                        if len(poi_seq) > 0 and len(times) > 0:
                            # Create trajectory as [[poi_id, timestamp], ...]
                            traj = [[int(poi), float(time)] for poi, time in zip(poi_seq, times)]
                            syn_s2_trajs.append(traj)
                    
                    # Clear GPU cache periodically during evaluation to prevent OOM
                    if torch.cuda.is_available() and i % 10 == 0:
                        torch.cuda.empty_cache()
            
            # Prepare POI profile for evaluation (required by evaluate_asyn_checkIn_trajs)
            poi_profile = {}
            for poi_id, poi_info in pois.items():
                poi_profile[poi_id] = [poi_info[1], poi_info[2]]  # [lat, lon]
            
            # Add center POI (POI 0)
            poi_profile[0] = [center_lat, center_lon]
            
            logger.info(f"Generated {len(syn_s2_trajs)} synthetic trajectories for evaluation")
            logger.info(f"Reference has {len(ori_test_trajs)} test trajectories")
            
            # Save generated synthetic trajectories to file
            if len(syn_s2_trajs) > 0:
                # Create results directory if it doesn't exist
                results_dir = exp_dir / "results"
                results_dir.mkdir(exist_ok=True)
                
                # Save synthetic trajectories as JSON
                syn_trajs_file = results_dir / f"syn_trajs_epoch_{epoch:03d}.json"
                
                # Prepare data for JSON serialization
                save_data = {
                    "epoch": epoch,
                    "num_trajectories": len(syn_s2_trajs),
                    "generation_time": datetime.datetime.now().isoformat(),
                    "trajectories": syn_s2_trajs,
                    "metadata": {
                        "num_eval_batches": num_eval_batches,
                        "eval_batch_size": eval_batch_size,
                        "num_reference_trajs": len(ori_test_trajs)
                    }
                }
                
                try:
                    with open(syn_trajs_file, 'w') as f:
                        json.dump(save_data, f, indent=2)
                    logger.info(f"Saved synthetic trajectories: {syn_trajs_file.name}")
                    
                except Exception as e:
                    logger.warning(f"Failed to save synthetic trajectories: {str(e)}")
            else:
                logger.warning("No synthetic trajectories to save")
            
            # Evaluate using asynchronous check-in trajectory evaluation
            if len(syn_s2_trajs) > 0 and len(ori_test_trajs) > 0:
                try:
                    # Wrap syn_s2_trajs in a list since evaluate_asyn_checkIn_trajs expects multi_syn_trajs
                    eval_results = TrajectoryEval.evaluate_asyn_checkIn_trajs(
                        ori_test_trajs, [syn_s2_trajs], poi_profile, config,
                        model_names=["Coarse2Fine"], do_plot=True, output_dir=str(results_dir / f"eval_plots_epoch_{epoch:03d}")
                    )
                    
                    if eval_results and len(eval_results) > 0:
                        # eval_results[0] contains metrics for our model
                        distance_js, radius_js, start_js, end_js, interval_js, duration_js, length_js, poi_dist_js = eval_results[0]
                        
                        logger.info(f"Epoch {epoch} Evaluation Metrics:")
                        logger.info(f"  Distance JS: {distance_js:.4f}")
                        logger.info(f"  Radius JS: {radius_js:.4f}")
                        logger.info(f"  Start Location JS: {start_js:.4f}")
                        logger.info(f"  End Location JS: {end_js:.4f}")
                        logger.info(f"  Interval JS: {interval_js:.4f}")
                        logger.info(f"  Duration JS: {duration_js:.4f}")
                        logger.info(f"  Length JS: {length_js:.4f}")
                        logger.info(f"  POI Distribution JS: {poi_dist_js:.4f}")
                        
                        # Calculate overall evaluation score (lower is better)
                        overall_score = np.mean([distance_js, radius_js, start_js, end_js, 
                                               interval_js, duration_js, length_js, poi_dist_js])
                        logger.info(f"  Overall Score: {overall_score:.4f}")
                        
                        # Track epoch results
                        epoch_result = {
                            "epoch": epoch,
                            "overall_score": float(overall_score),
                            "metrics": {
                                "distance_js": float(distance_js),
                                "radius_js": float(radius_js),
                                "start_js": float(start_js),
                                "end_js": float(end_js),
                                "interval_js": float(interval_js),
                                "duration_js": float(duration_js),
                                "length_js": float(length_js),
                                "poi_dist_js": float(poi_dist_js)
                            },
                            "num_syn_trajs": len(syn_s2_trajs),
                            "num_ref_trajs": len(ori_test_trajs),
                            "is_best": False  # Will update below if this is the best
                        }
                        epoch_results.append(epoch_result)
                        
                        # Update best model based on overall score
                        if overall_score < best_loss:
                            best_loss = overall_score
                            # Mark this epoch as the best
                            epoch_result["is_best"] = True
                            
                            # Save best model
                            best_model_path = model_save_dir / "best_model.pt"
                            torch.save({
                                'epoch': epoch,
                                'model_state_dict': model.state_dict(),
                                'optimizer_state_dict': optimizer.state_dict(),
                                'config': config,
                                'lat_mean': lat_mean,
                                'lat_std': lat_std,
                                'lon_mean': lon_mean,
                                'lon_std': lon_std,
                                'best_score': best_loss,
                            }, best_model_path)
                            logger.info(f"New best model saved with score: {best_loss:.4f}")
                            
                except Exception as e:
                    logger.warning(f"Evaluation failed: {str(e)}")
            else:
                logger.warning("Skipping evaluation: insufficient trajectories generated")
            
            # Set model back to training mode
            model.train()

        # Regular save intervals
        if epoch % config.training.saving_freq == 0:
            model_path = model_save_dir / f"model_epoch_{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
                'lat_mean': lat_mean,
                'lat_std': lat_std,
                'lon_mean': lon_mean,
                'lon_std': lon_std,
            }, model_path)
            logger.info(f"Saved model checkpoint at epoch {epoch}")

        for batch_idx, (c_gps, c_t, t_poi, t_gps, t_t, c_len, t_len) in enumerate(train_dataloader):
            # Move tensors to device with non_blocking for better performance
            c_gps = c_gps.to(device, non_blocking=True)
            c_t = c_t.to(device, non_blocking=True)
            t_poi = t_poi.to(device, non_blocking=True)
            t_t = t_t.to(device, non_blocking=True)
            c_len = c_len.to(device, non_blocking=True)
            t_len = t_len.to(device, non_blocking=True)
            
            # Clear gradients before forward pass
            optimizer.zero_grad()
            
            # Forward pass
            poi_logits, time_preds, mask, _ = model(c_gps, c_t, t_poi, t_t, c_len, t_len)
            
            # Compute loss
            total_loss, poi_loss, time_loss, spatial_loss = model.compute_loss(poi_logits, time_preds, t_poi, t_t, mask)
            
            # Save statistics (detach from graph to avoid retention)
            train_losses.append(total_loss.detach().cpu().item())
            poi_losses.append(poi_loss.detach().cpu().item())
            time_losses.append(time_loss.detach().cpu().item())
            spatial_losses.append(spatial_loss.detach().cpu().item())
            
            # Backward pass and optimization
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.s2_model.grad_clip)

            optimizer.step()
            
            # Clear GPU cache periodically to prevent memory accumulation
            if torch.cuda.is_available() and batch_idx % 5 == 0:
                torch.cuda.empty_cache()
        
        # Calculate average losses
        avg_train_loss = np.mean(train_losses)
        avg_poi_loss = np.mean(poi_losses)
        avg_time_loss = np.mean(time_losses)
        avg_spatial_loss = np.mean(spatial_losses)
        
        logger.info(f"Epoch {epoch} - Avg Loss: {avg_train_loss:.4f}, "
                   f"POI: {avg_poi_loss:.4f}, Time: {avg_time_loss:.4f}, "
                   f"Spatial: {avg_spatial_loss:.4f}")
        
        # GPU memory cleanup after each epoch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    logger.info("Stage 2 training completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='GeoGen Stage 2 Training')
    parser.add_argument('--config', type=str, default='config/stage2_config.yaml',
                        help='Path to the config file')
    parser.add_argument('--delta_loss', type=float)
    parser.add_argument('--length_loss', type=float)
    parser.add_argument('--main_loss', type=float)
    parser.add_argument('--predict', type=str,
                        choices=['noise', 'x0'],
                        help='Prediction type: noise or x0')

    args = parser.parse_args()
    config = load_config_from_yaml(args.config) if args.config.endswith(
        '.yaml') else load_config_from_json(args.config)

    # Override config with command line arguments if provided
    if args.delta_loss is not None:
        config.model.delta_loss = args.delta_loss
    if args.length_loss is not None:
        config.model.length_loss = args.length_loss
    if args.main_loss is not None:
        config.model.main_loss = args.main_loss
    if args.predict is not None:
        config.model.predict = args.predict

    root_dir = Path(__name__).resolve().parents[0]
    result_name = 'S2_{}_steps={}_len={}_{}_bs={}'.format(
        config.data.dataset, config.diffusion.num_diffusion_timesteps,
        config.data.traj_length, config.diffusion.beta_end,
        config.training.batch_size)
    exp_dir = root_dir / "outputs" / result_name
    for d in ["results", "models", "logs","Files"]:
        os.makedirs(exp_dir / d, exist_ok=True)
    print("All files saved path ---->>", exp_dir)
    timestamp = datetime.datetime.now().strftime("%m-%d-%H-%M-%S")
    files_save = exp_dir / 'Files' / (timestamp + '/')
    if not os.path.exists(files_save):
        os.makedirs(files_save)
    shutil.copy(args.config, files_save)

    logger = Logger(
        __name__,
        log_path=exp_dir / "logs" / (timestamp + '.log'),
        colorize=True,
    )
    log_info(config, logger)
    
    try:
        main(config, logger, exp_dir, timestamp)
    except RuntimeError as e:
        if "CUDA" in str(e) or "out of memory" in str(e).lower():
            logger.error(f"CUDA Error: {str(e)}")
            logger.error("Try reducing batch_size or max_seq_len in config")
        else:
            logger.error(f"Runtime error: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise
    finally:
        # Cleanup GPU resources
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
