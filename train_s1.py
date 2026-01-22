import numpy as np
import datetime
import os
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from utils.eval_utils import TrajectoryEval
from utils.traj_utils import get_stage1_trajs_GeoGen_V1
from utils.general_utils import *
from utils.logger import Logger, log_info
from utils.IO_utils import read_FS_trajs, read_FS_POI_info, read_GW_POI_info
from model.EMA import EMAHelper
from model.generator import SASGUNet
from model.diffusion import *
from pathlib import Path
import shutil
import argparse

def get_eval_scores(S1, S2):
    scores = [(s2 - s1) / (s1 + 1e-8) for s1 in S1 for s2 in S2]  # Add small epsilon to prevent division by zero
    return np.mean(scores), np.std(scores)

def compute_adaptive_weights(loss_components, target_ratios={'main': 0.7, 'length': 0.2, 'delta': 0.1}):
    """
    Compute adaptive weights to balance loss components based on their relative magnitudes
    
    Args:
        loss_components: Dictionary containing lists of loss values for each component
        target_ratios: Desired relative contribution of each loss component
    
    Returns:
        Dictionary of adaptive weights
    """
    if not all(len(loss_components[key]) > 5 for key in loss_components if target_ratios.get(key, 0) > 0):
        # Not enough samples yet, return original weights
        return None
    
    # Compute recent average loss magnitudes
    recent_losses = {}
    for key in ['main', 'length', 'delta']:
        if target_ratios.get(key, 0) > 0 and len(loss_components[key]) > 0:
            recent_losses[key] = np.mean(loss_components[key][-5:])  # Last 5 samples
    
    if len(recent_losses) <= 1:
        return None
        
    # Compute scaling factors to achieve target ratios
    adaptive_weights = {}
    main_loss = recent_losses.get('main', 1e-6)
    
    for key in ['main', 'length', 'delta']:
        if key in recent_losses and target_ratios.get(key, 0) > 0:
            if key == 'main':
                adaptive_weights[key] = target_ratios[key]
            else:
                # Scale relative to main loss to achieve target ratio
                target_contribution = target_ratios[key] / target_ratios['main']
                current_ratio = recent_losses[key] / main_loss
                adaptive_weights[key] = target_contribution / (current_ratio + 1e-8)
        else:
            adaptive_weights[key] = 0.0
    
    return adaptive_weights

def transform_s1_trajs_to_asyn_trajs(s1_trajs, interval=60, maintain_count=False):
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
            if maintain_count:
                # If maintain_count is True, use the visit_count directly
                visit_count = int(visit_count)
            else:
                visit_count = 1 if visit_count > 0.8 else 0

            for _ in range(visit_count):
                asyn_traj.append([timestamp, lat, lon])

        asyn_trajs.append(np.array(asyn_traj))
    return asyn_trajs

def main(config, logger, exp_dir): 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info("Using device: {}".format(device))
    unet = SASGUNet(config).to(device)
    
    # Initialize loss component tracking
    loss_components = {'main': [], 'length': [], 'delta': []}
    
    # Adaptive loss balancing (optional)
    adaptive_balancing = getattr(config.model, 'adaptive_loss_balancing', False)
    loss_weights = {
        'main': config.model.main_loss,
        'length': config.model.length_loss,
        'delta': config.model.delta_loss
    }

    if config.data.dataset.startswith('GW'):
        from utils.IO_utils import read_GW_trajs
        sampled_trajs = read_GW_trajs(config.data.traj_path_train)
        trajs_test = read_GW_trajs(config.data.traj_path_test)
        pois, cats = read_GW_POI_info(config.data.traj_path_full)
    else:
        sampled_trajs = read_FS_trajs(config.data.traj_path_train)
        trajs_test = read_FS_trajs(config.data.traj_path_test)
        pois, cats = read_FS_POI_info(config.data.traj_path_full)

    s1_syn_trajs_train, s1_delta_trajs_train, lat_mean, lat_std, lon_mean, lon_std, count_mean, count_std = get_stage1_trajs_GeoGen_V1(
        sampled_trajs,
        interval=config.data.interval,
        duration=config.data.duration,
        padding=config.data.padding,
        normalize=True
    )
    s1_syn_trajs_test, s1_delta_trajs_test, _, _, _, _, _, _ = get_stage1_trajs_GeoGen_V1(
        trajs_test,
        interval=config.data.interval,
        duration=config.data.duration,
        padding=config.data.padding,
        normalize=False
    )

    s1_syn_trajs_train = np.swapaxes(s1_syn_trajs_train, 1, 2)
    s1_delta_trajs_train = np.swapaxes(s1_delta_trajs_train, 1, 2)
    # ------------------------------------Stage One--------------------------------
    s1_syn_trajs_train = torch.from_numpy(s1_syn_trajs_train).float()
    s1_delta_trajs_train = torch.from_numpy(s1_delta_trajs_train).float()
    dataset = TensorDataset(s1_syn_trajs_train, s1_delta_trajs_train)
    dataloader = DataLoader(dataset,
                            batch_size=config.training.batch_size,
                            shuffle=True,
                            num_workers=4)

    # Training params
    # Set up some parameters
    n_steps = config.diffusion.num_diffusion_timesteps
    beta = torch.linspace(config.diffusion.beta_start,
                          config.diffusion.beta_end, n_steps).to(device)
    alpha = 1. - beta
    alpha_bar = torch.cumprod(alpha, dim=0)

    losses = []  # Store losses for later plotting
    # optimizer
    optim = torch.optim.AdamW(unet.parameters(), lr=config.training.learning_rate)  # Optimizer

    # EMA
    if config.model.ema:
        ema_helper = EMAHelper(mu=config.model.ema_rate)
        ema_helper.register(unet)
    else:
        ema_helper = None

    # new filefold for save model pt
    timestamp = datetime.datetime.now().strftime("%m-%d-%H-%M-%S")
    model_save = exp_dir / 'models' / (timestamp + '/')
    if not os.path.exists(model_save):
        os.makedirs(model_save)

    ori_s1 = transform_s1_trajs_to_asyn_trajs(s1_syn_trajs_test)

    # test divergence between Training Data and testing Data
    s1_syn_trajs_train = np.swapaxes(s1_syn_trajs_train, 1, 2)
    s1_syn_trajs_train[:, :, 1] = s1_syn_trajs_train[:, :, 1] * lat_std + lat_mean
    s1_syn_trajs_train[:, :, 2] = s1_syn_trajs_train[:, :, 2] * lon_std + lon_mean
    s1_syn_trajs_train[:, :, 0] = s1_syn_trajs_train[:, :, 0] * count_std + count_mean
    ori_s1_2 = transform_s1_trajs_to_asyn_trajs(s1_syn_trajs_train)
    # Wrap ori_s1_2 in a list since the function expects multi_syn_trajs: List[List]
    bs_metrics = TrajectoryEval.evaluate_syn_GPS_trajs(ori_s1, [ori_s1_2], config)

    # normalize the s1_syn_trajs_train
    s1_syn_trajs_train[:, :, 1] = (s1_syn_trajs_train[:, :, 1] - lat_mean) / lat_std
    s1_syn_trajs_train[:, :, 2] = (s1_syn_trajs_train[:, :, 2] - lon_mean) / lon_std
    s1_syn_trajs_train[:, :, 0] = (s1_syn_trajs_train[:, :, 0] - count_mean) / count_std

    best_model, best_score = -1, 1000000
    for epoch in range(1, config.training.n_epochs + 1):
        if (epoch) % config.training.test_freq == 0:
            logger.info("<----Test: Epoch-{}---->".format(epoch))
            # Set model to evaluation mode
            unet.eval()
            # Test the model
            syn_s1_res = []
            all_sampled_trajs = []  # Collect all synchronized trajectories
            skip = n_steps // config.testing.timestamp
            seq = range(0, n_steps, skip)

            for i in range(config.testing.num_batch):
                x = torch.randn(config.testing.batch_size, config.model.in_channels,
                                config.data.traj_length).to(device)
                ims = []
                n = x.size(0)
                seq_next = [-1] + list(seq[:-1])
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
                sampled_trajs = ims[-1].cpu().numpy()
                sampled_trajs = np.swapaxes(sampled_trajs, 1, 2)

                # recover the synchronous trajectories
                sampled_trajs[:, :, 1] = sampled_trajs[:, :, 1] * lat_std + lat_mean
                sampled_trajs[:, :, 2] = sampled_trajs[:, :, 2] * lon_std + lon_mean
                sampled_trajs[:, :, 0] = sampled_trajs[:, :, 0] * count_std + count_mean

                # clip count values to be non-negative
                sampled_trajs[:, :, 0] = np.clip(sampled_trajs[:, :, 0], 0, None)
                
                # Collect all synchronized trajectories
                all_sampled_trajs.append(sampled_trajs)

                asyn_trajs = transform_s1_trajs_to_asyn_trajs(sampled_trajs)
                syn_s1_res.extend(asyn_trajs)

            results = TrajectoryEval.evaluate_syn_GPS_trajs(ori_s1, [syn_s1_res], config)
            distance_js, radius_js, interval_js, duration_js, length_js = results[0]  # Get first (and only) result
            score = get_eval_scores(bs_metrics, [distance_js, radius_js, interval_js, duration_js, length_js])[0]
            if score < best_score:
                best_model = epoch
                best_score = score

            # save generated trajectories into files
            # Save synchronous trajectories (raw generated samples from all batches)
            all_sync_trajs = np.concatenate(all_sampled_trajs, axis=0)
            save_dir = exp_dir / 'results' / timestamp
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            sync_trajs_save = save_dir / f"sync_trajs_epoch_{epoch:03d}.npy"
            np.save(sync_trajs_save, all_sync_trajs)

            logger.info(
                f"Epoch {epoch} - Distance: {distance_js}, Radius: {radius_js}, Interval: {interval_js}, Duration: {duration_js}, Length: {length_js}, Score: {score:.4f}, Best Model: {best_model}, Best Score: {best_score:.4f}"
            )

        # Set model to training mode
        unet.train()
        logger.info("<----Train: Epoch-{}---->".format(epoch))
        for i, (train_x, train_delta) in enumerate(dataloader):
            x0 = train_x.to(device)
            x0_delta = train_delta.to(device)
            t = torch.randint(low=0, high=n_steps,
                              size=(len(x0) // 2 + 1, )).to(device)
            t = torch.cat([t, n_steps - t - 1], dim=0)[:len(x0)]
            # Get the noised images (xt) and the noise (our target)
            xt, noise = q_xt_x0(x0, t, alpha_bar)
            # Run prediction through the network to get its predictions
            pred = unet(xt.float(), t)
            # Initialize loss components
            loss = 0.0
            main_loss_val = 0.0
            length_loss_val = 0.0
            delta_loss_val = 0.0
            
            # Use adaptive weights if enabled and available
            current_weights = loss_weights.copy()
            if adaptive_balancing and epoch > 2:  # Start adapting after a few epochs
                adaptive_weights = compute_adaptive_weights(loss_components)
                if adaptive_weights is not None:
                    current_weights.update(adaptive_weights)
            
            if config.model.predict == 'noise':
                alpha_bar_t = alpha_bar[t]
                alpha_bar_t_expanded = alpha_bar_t.view(-1, 1, 1)  # Reshape to (bs, 1, 1) for broadcasting
                estimated_x0 = (xt - (
                        1 - alpha_bar_t_expanded).sqrt() * pred) / alpha_bar_t_expanded.sqrt()
                
                # Main noise prediction loss
                main_loss_val = F.mse_loss(noise.float(), pred)
                loss += main_loss_val * current_weights['main']
                
                if current_weights['length'] != 0:
                    # Length loss - comparing trajectory lengths
                    pred_length = torch.sum(estimated_x0[:, 0, :], dim=1)
                    x0_length = torch.sum(x0[:, 0, :], dim=1)
                    raw_length_loss = F.mse_loss(pred_length, x0_length)
                    
                    # Aggressive normalization: scale by both mean and variance of lengths
                    length_mean = torch.clamp(x0_length.mean().detach(), min=1.0)
                    length_std = torch.clamp(x0_length.std().detach(), min=1.0)
                    length_loss_val = raw_length_loss / (length_mean * length_std + 1e-6)
                    loss += current_weights['length'] * length_loss_val
                    
                if current_weights['delta'] != 0:
                    # Delta loss - comparing spatial differences between consecutive points
                    delta_tensor = torch.zeros_like(pred)
                    delta_tensor[:, :, 1:] = estimated_x0[:, :, 1:] - estimated_x0[:, :, :-1]
                    raw_delta_loss = F.mse_loss(x0_delta[:,1:,1:].float(), delta_tensor[:,1:,1:])
                    
                    # Aggressive normalization: scale by coordinate statistics
                    coord_mean = torch.abs(x0[:, 1:, :]).mean().detach()
                    coord_std = torch.clamp(torch.std(x0[:, 1:, :]).detach(), min=1e-3)
                    delta_loss_val = raw_delta_loss / (coord_mean * coord_std + 1e-6)
                    loss += current_weights['delta'] * delta_loss_val
            elif config.model.predict == 'x0':
                # Main x0 prediction loss
                main_loss_val = F.mse_loss(x0.float(), pred)
                loss += main_loss_val * current_weights['main']
                
                if current_weights['length'] != 0:
                    # Length loss - comparing trajectory lengths
                    pred_length = torch.sum(pred[:, 0, :], dim=1)
                    x0_length = torch.sum(x0[:, 0, :], dim=1)
                    raw_length_loss = F.mse_loss(pred_length, x0_length)
                    
                    # Aggressive normalization: scale by both mean and variance of lengths
                    length_mean = torch.clamp(x0_length.mean().detach(), min=1.0)
                    length_std = torch.clamp(x0_length.std().detach(), min=1.0)
                    length_loss_val = raw_length_loss / (length_mean * length_std + 1e-6)
                    loss += current_weights['length'] * length_loss_val
                    
                if current_weights['delta'] != 0:
                    # Delta loss - comparing spatial differences between consecutive points
                    delta_tensor = torch.zeros_like(pred)
                    delta_tensor[:, :, 1:] = pred[:, :, 1:] - pred[:, :, :-1]
                    raw_delta_loss = F.mse_loss(x0_delta[:,1:,1:].float(), delta_tensor[:,1:,1:])
                    
                    # Aggressive normalization: scale by coordinate statistics
                    coord_mean = torch.abs(x0[:, 1:, :]).mean().detach()
                    coord_std = torch.clamp(torch.std(x0[:, 1:, :]).detach(), min=1e-3)
                    delta_loss_val = raw_delta_loss / (coord_mean * coord_std + 1e-6)
                    loss += current_weights['delta'] * delta_loss_val
            # Store the loss for later viewing
            losses.append(loss.item())
            
            # Store individual loss components for monitoring (every 10 batches)
            if len(losses) % 40 == 0:
                loss_components['main'].append(main_loss_val.item() if main_loss_val != 0 else 0)
                loss_components['length'].append(length_loss_val.item() if length_loss_val != 0 else 0)
                loss_components['delta'].append(delta_loss_val.item() if delta_loss_val != 0 else 0)
                    
            optim.zero_grad()
            loss.backward()
            optim.step()
            if config.model.ema:
                ema_helper.update(unet)

        # Enhanced logging with loss component breakdown
        avg_loss = np.mean(losses)
        log_msg = "Epoch {}: Total Loss: {:.4f}".format(epoch, avg_loss)
        
        if len(loss_components['main']) > 0:
            avg_main = np.mean(loss_components['main'][-10:])  # Last 10 samples
            avg_length = np.mean(loss_components['length'][-10:])
            avg_delta = np.mean(loss_components['delta'][-10:])
            log_msg += f" | Main: {avg_main:.4f}, Length: {avg_length:.4f}, Delta: {avg_delta:.4f}"
            
            # Log current weights if using adaptive balancing
            if adaptive_balancing and epoch > 2:
                adaptive_weights = compute_adaptive_weights(loss_components)
                if adaptive_weights is not None:
                    log_msg += f" | Weights - Main: {adaptive_weights['main']:.3f}, Length: {adaptive_weights['length']:.3f}, Delta: {adaptive_weights['delta']:.3f}"
            
        logger.info(log_msg)

        if (epoch) % config.training.saving_freq == 0:
            logger.info("<----Save: Epoch-{}---->".format(epoch))
            m_path = model_save / f"unet_{epoch}.pt"
            torch.save(unet.state_dict(), m_path)
            m_path = exp_dir / 'results' / f"loss_{epoch}.npy"
            np.save(m_path, np.array(losses))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='GeoGen Stage 1 Training')
    parser.add_argument('--config', type=str, default='config/stage1_config.yaml',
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
    result_name = 'S1_{}_steps={}_len={}_{}_bs={}'.format(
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
    main(config, logger, exp_dir)
