import pandas as pd

def read_FS_df(path):
    columns = [
            'user_id',                 # string (anonymized)
            'venue_id',                # string (Foursquare)
            'venue_category_id',       # string (Foursquare)
            'venue_category_name',     # string (Foursquare)
            'latitude',                # float
            'longitude',               # float
            'timezone_offset',         # int (in minutes)
            'utc_time',                 # datetime
            'local_time',               # datetime
            'time_offset',
            'traj_id'                # int (trajectory id
        ]

    dtype = {
        'user_id': 'int16',
        'venue_id': 'int16',
        'venue_category_id': 'float32',
        'venue_category_name': 'str',
        'latitude': 'float32',
        'longitude': 'float32',
        'timezone_offset': 'int16',
        'time_offset': 'float32',
        'traj_id': 'int16'
    }
    df = pd.read_csv(
        path,
        sep=',',
        names=columns,
        dtype=dtype,
        parse_dates=['utc_time', 'local_time'],
        encoding='latin1',
        skiprows=1
    )
    df['time_offset'] = df['time_offset'].round().astype('int16')
    return df

def read_GW_df(path):
    # user_id,local_time,latitude,longitude,venue_id,time_offset,traj_id
    columns = [
        'user_id',                 # int (anonymized)
        'local_time',              # string (Foursquare)
        'latitude',                # float (Foursquare)
        'longitude',               # float (Foursquare)
        'venue_id',                # string (Foursquare)
        'time_offset',             # int (in seconds)
        'traj_id'                  # int (trajectory id)
    ]

    dtype = {
        'user_id': 'int16',
        'latitude': 'float32',
        'longitude': 'float32',
        'venue_id': 'int16',
        'time_offset': 'float32',
        'traj_id': 'int16'
    }

    df = pd.read_csv(
        path,
        sep=',',
        names=columns,
        dtype=dtype,
        parse_dates=['local_time'],
        encoding='latin1',
        skiprows=1
    )
    df['time_offset'] = df['time_offset'].round().astype('int32')
    return df

def read_FS_trajs(path):
    df = read_FS_df(path)
    df = df.sort_values(by=['traj_id', 'time_offset'])

    trajs = []
    for traj_id, traj_df in df.groupby('traj_id'):
        traj = traj_df[['venue_category_id', 'venue_id','latitude', 'longitude', 'time_offset']].values
        trajs.append(traj)
    return trajs

def read_GW_trajs(path):
    df = read_GW_df(path)
    # add 'venue_category_id' column
    df['venue_category_id'] = -1  # Placeholder for category ID, as GW dataset does not have this info
    df = df.sort_values(by=['traj_id', 'time_offset'])
    trajs = []

    for traj_id, traj_df in df.groupby('traj_id'):
        traj = traj_df[['venue_category_id', 'venue_id','latitude', 'longitude', 'time_offset']].values
        trajs.append(traj)
    return trajs

def get_visit_distribution(timestamps, duration, granularity=60):
    """
    Get the visit distribution for a given trajectory.

    Parameters:
    - timestamps: list of timestamps (in seconds)
    - duration: duration of the trajectory (in seconds)
    - granularity: granularity of the distribution (default is 60 seconds)

    Returns:
    - visit_distribution: list of visit counts for each time bin
    """
    num_bins = int(duration / granularity)
    visit_distribution = [0] * num_bins

    for ts in timestamps:
        bin_index = int(ts // granularity)
        if bin_index < num_bins:
            visit_distribution[bin_index] += 1

    return visit_distribution

def read_FS_POI_info(path):
    df = read_FS_df(path)
    pois = {}
    for poi_id, poi_df in df.groupby('venue_id'):
        poi_info = poi_df[['venue_category_id', 'latitude', 'longitude']].values[0].tolist()
        # get visit distribution
        timestamps = poi_df['time_offset'].values
        poi_info.append(timestamps)
        pois[poi_id] = poi_info

    cats = {}
    for cat_id, cat_df in df.groupby('venue_category_id'):
        cat_name = cat_df[['venue_category_name']].values[0][0]
        cat_pois = cat_df[['venue_id']].values.tolist()
        # get visit distribution
        timestamps = cat_df['time_offset'].values
        cats[cat_id] = [cat_name, cat_pois, timestamps]
    return pois, cats

def read_GW_POI_info(path):
    df = read_GW_df(path)
    pois = {}
    for poi_id, poi_df in df.groupby('venue_id'):
        poi_info = poi_df[['latitude', 'longitude']].values[0].tolist()
        # get visit distribution
        timestamps = poi_df['time_offset'].values
        poi_info.append(timestamps)
        pois[poi_id] = poi_info

    cats = {}
    return pois, cats


if __name__ == "__main__":
    from utils.paths import *
    path = PROCESSED_DATA_DIR / 'nyc' / 'nyc_train_trajs.csv'
    trajs = read_FS_trajs(path)
    pois, cats = read_FS_POI_info(path)
    print(f"Number of trajectories: {len(trajs)}")
    print(f"Number of POIs: {len(pois.keys())}")
    print(f"Number of categories: {len(cats.keys())}")
