import numpy as np

# ---------------------- GeoGen ----------------------
def get_trajs_GeoGen_V1(trajs, stage=1, interval=60, duration=60 * 24 * 7,
                        padding='interpolate', center_lat=None, center_lon=None,
                        normalize=False, lat_mean=None, lat_std=None,
                        lon_mean=None, lon_std=None, count_mean=None, count_std=None):
    """
    Unified function to process trajectories for both stages of GeoGen model

    :param trajs: list of trajectories (ndnarray)
    :param stage: 1 for stage one processing, 2 for stage two processing
    :param interval: time interval for synchronization (in minutes)
    :param duration: total duration of the trajectory (in minutes)
    :param padding: padding values for missing lat and lon data: "interpolate" or "replicate" or "fixed"
    :param center_lat: start latitude for padding
    :param center_lon: start longitude for padding
    :param normalize: whether to normalize the trajectories
    :param lat_mean: mean latitude for normalization
    :param lat_std: std of latitude for normalization
    :param lon_mean: mean longitude for normalization
    :param lon_std: std of longitude for normalization
    :param count_mean: mean count for normalization (stage 1 only)
    :param count_std: std of count for normalization (stage 1 only)
    :return: processed trajectories according to stage
    """
    num_slots = int(duration / interval)

    # For both stages: Calculate coordinate statistics if needed for normalization
    if normalize and (lat_mean is None or lat_std is None or lon_mean is None or lon_std is None):
        lat_mean, lat_std, lon_mean, lon_std = get_lat_lon_mean_std(trajs)

    # For stage 2 outputs
    if stage == 2:
        coarse_timestamp = []
        coarse_gps = []
        coarse_lengths = []
        target_poi = []
        target_gps = []
        target_timestamp = []
        target_lengths = []

    # For stage 1 outputs
    if stage == 1:
        s1_syn_trajs = []
        s1_delta_trajs = []

        if center_lat is None or center_lon is None:
            center_lat, center_lon = get_center_coordinate_from_trajs(trajs)

        if normalize and (count_mean is None or count_std is None):
            # We'll calculate these later after processing trajectories
            pass

    for traj in trajs:
        ci_timestamps = (traj[:, 4] + interval) // interval - 1
        ci_timestamps = ci_timestamps.astype(int)

        # Ensure timestamps are within bounds
        ci_timestamps = np.clip(ci_timestamps, 0, num_slots - 1)
        if len(ci_timestamps) == 0:
            continue

        # Common processing for both stages
        syn_traj = np.zeros((num_slots, 3))  # (num of visit, lat, lon)
        for i, slot in enumerate(ci_timestamps):
            syn_traj[slot, 0] += 1
            syn_traj[slot, 1] += traj[i, 2]
            syn_traj[slot, 2] += traj[i, 3]

        # Compute average coordinates for slots with visits
        mask = syn_traj[:, 0] > 0
        if np.any(mask):
            syn_traj[mask, 1] /= syn_traj[mask, 0]
            syn_traj[mask, 2] /= syn_traj[mask, 0]
        
        for i, slot in enumerate(ci_timestamps):
            syn_traj[slot, 0] = 1

        # Handle NaN values that might occur due to division
        syn_traj = np.nan_to_num(syn_traj, nan=0.0)

        if stage == 2:
            # Stage 2 specific processing
            c_gps = []

            unique_ci_timestamps = np.unique(ci_timestamps)
            ci_length = len(unique_ci_timestamps)

            # Extract coarse-grained GPS points at unique timestamps
            for slot in unique_ci_timestamps:
                c_gps.append([syn_traj[slot, 1], syn_traj[slot, 2]])
            ci_timestamps_array = unique_ci_timestamps * interval

            # Extract target information
            pois = traj[:, 1].astype(int)
            cats = traj[:, 0].astype(int)
            t_lats, t_lons = traj[:, 2], traj[:, 3]
            t_gps = np.array([t_lats, t_lons]).T
            t_timestamps = traj[:, 4].astype(int)
            t_length = len(t_timestamps)

            if normalize:
                c_gps = np.array(c_gps)
                if len(c_gps) > 0:  # Only normalize if there are points
                    c_gps[:, 0] = (c_gps[:, 0] - lat_mean) / lat_std
                    c_gps[:, 1] = (c_gps[:, 1] - lon_mean) / lon_std

                t_gps[:, 0] = (t_gps[:, 0] - lat_mean) / lat_std
                t_gps[:, 1] = (t_gps[:, 1] - lon_mean) / lon_std

            ci_timestamps_array = ci_timestamps_array / duration
            t_timestamps = t_timestamps / duration

            # Store results
            coarse_gps.append(c_gps)
            coarse_timestamp.append(ci_timestamps_array)
            target_poi.append(pois)
            target_gps.append(t_gps)
            target_timestamp.append(t_timestamps)
            coarse_lengths.append(ci_length)
            target_lengths.append(t_length)

        elif stage == 1:
            # Stage 1 specific processing
            delta_syn_traj = np.zeros((num_slots, 3))  # (num of visit, delta_lat, delta_lon)

            # Set the starting and end points
            if syn_traj[0, 1] == 0 and syn_traj[0, 2] == 0:
                syn_traj[0, 1] = center_lat
                syn_traj[0, 2] = center_lon
            if syn_traj[-1, 1] == 0 and syn_traj[-1, 2] == 0:
                syn_traj[-1, 1] = center_lat
                syn_traj[-1, 2] = center_lon

            # Handle padding for missing coordinate data
            if padding == 'interpolate':
                p_f = 0
                valid_indices = []
                # First, find indices with valid coordinates
                for i in range(num_slots):
                    if syn_traj[i, 1] != 0 and syn_traj[i, 2] != 0:
                        valid_indices.append(i)
                        if len(valid_indices) > 1:
                            # Interpolate between last two valid points
                            start_idx = valid_indices[-2]
                            end_idx = valid_indices[-1]
                            for j in range(start_idx + 1, end_idx):
                                ratio = (j - start_idx) / (end_idx - start_idx)
                                syn_traj[j, 1] = syn_traj[start_idx, 1] + (syn_traj[end_idx, 1] - syn_traj[start_idx, 1]) * ratio
                                syn_traj[j, 2] = syn_traj[start_idx, 2] + (syn_traj[end_idx, 2] - syn_traj[start_idx, 2]) * ratio
            elif padding == 'replicate':
                for i in range(1, num_slots):
                    if syn_traj[i, 1] == 0 and syn_traj[i, 2] == 0:
                        syn_traj[i, 1] = syn_traj[i - 1, 1]
                        syn_traj[i, 2] = syn_traj[i - 1, 2]
            elif padding == 'fixed':
                for i in range(1, num_slots):
                    if syn_traj[i, 1] == 0 and syn_traj[i, 2] == 0:
                        syn_traj[i, 1] = center_lat
                        syn_traj[i, 2] = center_lon

            # Calculate delta lat and lon
            for i in range(1, num_slots):
                delta_syn_traj[i, 0] = syn_traj[i, 0]
                delta_syn_traj[i, 1] = syn_traj[i, 1] - syn_traj[i - 1, 1]
                delta_syn_traj[i, 2] = syn_traj[i, 2] - syn_traj[i - 1, 2]

            s1_syn_trajs.append(syn_traj)
            s1_delta_trajs.append(delta_syn_traj)

    # Stage 1 normalization and return
    if stage == 1:
        # Calculate count statistics if normalizing but not provided
        if normalize and (count_mean is None or count_std is None):
            counts = [traj[i, 0] for traj in s1_syn_trajs for i in range(len(traj))]
            count_mean = np.mean(counts) if counts else 0
            count_std = np.std(counts) if counts else 1
            # Avoid division by zero
            count_std = count_std if count_std > 0 else 1

        if normalize:
            # Ensure stats are valid
            lat_std = lat_std if lat_std > 0 else 1
            lon_std = lon_std if lon_std > 0 else 1

            # Normalize the trajectories
            for i in range(len(s1_syn_trajs)):
                s1_syn_trajs[i][:, 1] = (s1_syn_trajs[i][:, 1] - lat_mean) / lat_std
                s1_syn_trajs[i][:, 2] = (s1_syn_trajs[i][:, 2] - lon_mean) / lon_std
                s1_delta_trajs[i][:, 1] = s1_delta_trajs[i][:, 1] / lat_std  # Delta values don't need mean subtraction
                s1_delta_trajs[i][:, 2] = s1_delta_trajs[i][:, 2] / lon_std
                s1_syn_trajs[i][:, 0] = (s1_syn_trajs[i][:, 0] - count_mean) / count_std
                s1_delta_trajs[i][:, 0] = (s1_delta_trajs[i][:, 0] - count_mean) / count_std

        s1_syn_trajs = np.array(s1_syn_trajs)
        s1_delta_trajs = np.array(s1_delta_trajs)
        return s1_syn_trajs, s1_delta_trajs, lat_mean, lat_std, lon_mean, lon_std, count_mean, count_std

    # Stage 2 return
    elif stage == 2:
        return coarse_gps, coarse_timestamp, target_poi, target_gps, target_timestamp, coarse_lengths, target_lengths

def get_stage_two_trajs_GeoGen_V1(trajs, interval=60, duration=60 * 24 * 7,
                                  normalize=False, lat_mean=None, lat_std=None, lon_mean=None, lon_std=None,):
    """
    :param trajs: list of trajectories (ndnarray)
    :param interval: time interval for synchronization (in minutes)
    :param duration: total duration of the trajectory (in minutes)
    :param padding: padding values for missing lat and lon data: "interpolate" or "replicate" or "fixed"
    :param center_lat: start latitude for padding
    :param center_lon: start longitude for padding
    :return: ndarray of synchronous trajectories [[['venue_category_id', 'venue_id','latitude', 'longitude'], [], ..., []], [], ...]
    """
    return get_trajs_GeoGen_V1(trajs, stage=2, interval=interval, duration=duration,
                               normalize=normalize, lat_mean=lat_mean, lat_std=lat_std,
                               lon_mean=lon_mean, lon_std=lon_std)

# V2: Stage 1: Synchronous Coarse-grained sequence(# of ci, lat, lon); Stage 2: Asynchronous Trajectories
def get_stage1_trajs_GeoGen_V1(trajs, interval=60, duration=60 * 24 * 7,
                               padding='interpolate', center_lat=None, center_lon=None,
                               normalize=False):
    """
    Wrapper function for get_stage_one_trajs_GeoGen_V1 for backward compatibility.
    """
    return get_stage_one_trajs_GeoGen_V1(trajs, interval, duration, padding, center_lat, center_lon, normalize)

def get_stage_one_trajs_GeoGen_V1(trajs, interval=60, duration=60 * 24 * 7,
                               padding='interpolate', center_lat=None, center_lon=None,
                               normalize=False):
    """
    :param trajs: list of trajectories (ndnarray)
    :param interval: time interval for synchronization (in minutes)
    :param duration: total duration of the trajectory (in minutes)
    :param padding: padding values for missing lat and lon data: "interpolate" or "replicate" or "fixed"
    :param center_lat: start latitude for padding
    :param center_lon: start longitude for padding
    :return: ndarray of synchronous trajectories [[['venue_category_id', 'venue_id','latitude', 'longitude'], [], ..., []], [], ...]
    """
    return get_trajs_GeoGen_V1(trajs, stage=1, interval=interval, duration=duration,
                               padding=padding, center_lat=center_lat, center_lon=center_lon,
                               normalize=normalize)

def get_center_coordinate_from_trajs(trajs):
    """
    :param trajs: list of trajectories (ndnarray)
    :return: start coordinate of each trajectory
    """
    lats = [lat for traj in trajs for lat in traj[:, 2]]
    lons = [lon for traj in trajs for lon in traj[:, 3]]
    return np.mean(lats), np.mean(lons)

def transform_syn_trajs_to_asyn_trajs(syn_traj, spatial_dim=2):
    """
    :param syn_traj: synchronous trajectory
    :return: transformed asynchronous trajectory
    """

def get_lat_lon_mean_std(trajs):
    """
    :param trajs: list of trajectories (ndnarray)
    :return: mean and std of latitude and longitude
    """
    lats = [p[2] for traj in trajs for p in traj]
    lons = [p[3] for traj in trajs for p in traj]
    lat_mean, lat_std = np.mean(lats), np.std(lats)
    lon_mean, lon_std = np.mean(lons), np.std(lons)
    return lat_mean, lat_std, lon_mean, lon_std

if __name__ == "__main__":
    from utils.IO_utils import *
    from utils.paths import PROCESSED_DATA_DIR

    # Example usage
    config = {
        'paths': {
            'training_traj': 'nyc/nyc_train_trajs.csv',
            'full_traj': 'nyc/nyc_trajs_full.csv',
        },
        'interval': 60,
        'duration': 60 * 24 * 7,
        'padding': 'interpolate',
        'replicate_prior': False,
    }

    trajs = read_FS_trajs(PROCESSED_DATA_DIR / config['paths']['training_traj'])
    pois, cats = read_FS_POI_info(PROCESSED_DATA_DIR / config['paths']['full_traj'])

    # s1_syn_trajs, s2_asyn_trajs = get_two_stage_trajs_GeoGen_V2(
    #     trajs,
    #     interval=config['interval'],
    #     duration=config['duration'],
    #     padding=config['padding'],
    #     replicate_prior=config['replicate_prior']
    # )
    # s1_syn_trajs, s1_delta_trajs, s2_asyn_trajs = get_stage_one_trajs_GeoGen_V1(
    #     trajs,
    #     interval=config['interval'],
    #     duration=config['duration'],
    #     padding=config['padding']
    # )

    # get stage-one data
    s1_syn_trajs, s1_delta_trajs, lat_mean, lat_std, lon_mean, lon_std, count_mean, count_std = get_stage_one_trajs_GeoGen_V1(
        trajs,
        interval=config['interval'],
        duration=config['duration'],
        padding=config['padding'],
        center_lat=None,
        center_lon=None,
        normalize=False
    )

    # get stage-two data
    coarse_gps, coarse_timestamp, target_poi, target_gps, target_timestamp, coarse_lengths, target_lengths = get_stage_two_trajs_GeoGen_V1(
        trajs,
    interval=config['interval'],
    duration=config['duration'],
    normalize=False)

    print(coarse_gps)
    print(coarse_timestamp)
    print(target_poi)
