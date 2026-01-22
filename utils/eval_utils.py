from typing import Tuple, Union, Any, List, Dict

import numpy as np
import scipy
from math import radians, cos, sin, asin, sqrt
import os
# Add matplotlib for plotting capabilities
import matplotlib.pyplot as plt
from cycler import cycler


class GeneralUtils(object):

    @staticmethod
    def haversine(lat1, lon1, lat2, lon2):
        """
        Calculate the great circle distance in kilometers between two points on the earth (specified in decimal degrees)
        """
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        c = 2 * asin(sqrt(a))
        r = 6371  # Radius of earth in kilometers.
        return c * r

    @staticmethod
    def get_quantile(arr, q):
        arr = np.array(arr)
        if len(arr) == 0:
            return 0
        return np.quantile(arr, q)

    @staticmethod
    def filter_values_by_quantile(arr, low, high):
        arr = np.array(arr)
        if len(arr) == 0:
            return np.array([]), 0, 0
        low_value = GeneralUtils.get_quantile(arr, low)
        high_value = GeneralUtils.get_quantile(arr, high)
        return arr[(arr >= low_value) & (arr <= high_value)], low_value, high_value

    @staticmethod
    def get_top_k_indices(data_dist, k):
        """
        Get the indices of the top-k most frequent items from a distribution.
        """
        # Ensure k is not larger than the number of available items
        k = min(k, len(data_dist))
        # Get the indices that would sort the array in descending order, and take the top k
        return np.argsort(data_dist)[::-1][:k]


class SimilarityUtils(object):
    """
    some commonly-used evaluation tools and functions
    """

    @staticmethod
    def filter_zero(arr):
        arr = np.array(arr)
        filtered_arr = np.array(list(filter(lambda x: x != 0., arr)))
        return filtered_arr

    @staticmethod
    def arr_to_distribution(arr, min_val, max_val, bins):
        arr = np.array(arr)
        if len(arr) == 0:
            return np.zeros(bins), np.linspace(min_val, max_val, bins)
        # Use np.linspace to create bin edges to avoid floating point issues with np.arange
        bin_edges = np.linspace(min_val, max_val, bins + 1)
        distribution, _ = np.histogram(arr, bin_edges)
        # Return bin midpoints for plotting
        base = (bin_edges[:-1] + bin_edges[1:]) / 2
        return distribution, base

    @staticmethod
    def get_js_divergence(p1, p2):
        p1 = p1 / (p1.sum() + 1e-14)
        p2 = p2 / (p2.sum() + 1e-14)
        m = (p1 + p2) / 2
        js = 0.5 * scipy.stats.entropy(p1, m, base=2) + 0.5 * scipy.stats.entropy(p2, m, base=2)
        return js


class MetricCalculationUtils(object):
    """
    Location-level: 1. start loc, 2. end loc, 3. loc transition, 4. loc density
    Spatial-level: 1. distance, 2. radius
    Temporal-level: 1. interval, 2. duration
    Other: 1. length
    """

    @staticmethod
    def get_start_loc_dist(arrs, loc_num):
        dist = np.zeros(loc_num)
        for traj in arrs:
            if len(traj) > 0: dist[traj[0]] += 1
        return dist / (dist.sum() + 1e-14)

    @staticmethod
    def get_end_loc_dist(arrs, loc_num):
        dist = np.zeros(loc_num)
        for traj in arrs:
            if len(traj) > 0: dist[traj[-1]] += 1
        return dist / (dist.sum() + 1e-14)

    @staticmethod
    def get_transition_loc_dist(arrs, loc_num):
        dist = np.zeros((loc_num, loc_num))
        for traj in arrs:
            for i in range(len(traj) - 1):
                if traj[i] >= loc_num or traj[i + 1] >= loc_num: continue
                dist[traj[i], traj[i + 1]] += 1
        dist = dist / (dist.sum() + 1e-14)
        return dist.reshape(-1)

    @staticmethod
    def get_density_loc_dist(arrs, loc_num):
        dist = np.zeros(loc_num)
        for arr in arrs:
            for p in arr:
                if p >= loc_num: continue
                dist[p] += 1
        return dist / (dist.sum() + 1e-14)

    @staticmethod
    def get_length_loc_dist(arrs, max_len):
        dist = np.zeros(max_len + 1)
        for traj in arrs:
            if len(traj) > max_len: continue
            dist[len(traj)] += 1
        return dist / (dist.sum() + 1e-14)

    @staticmethod
    def get_length_loc_values(arrs):
        return [len(traj) for traj in arrs]

    @staticmethod
    def get_travel_distance_dist(arrs, min_distance, max_distance, num_bin=10000, distance_type='haversine'):
        values = MetricCalculationUtils.get_travel_distance_values(arrs, distance_type)
        distance_dist, base = SimilarityUtils.arr_to_distribution(values, min_distance, max_distance, num_bin)
        return distance_dist, base

    @staticmethod
    def get_travel_distance_values(arrs, distance_type='haversine'):
        values = []
        for traj in arrs:
            total_distance = 0
            for i in range(len(traj) - 1):
                lat1, lon1 = traj[i]
                lat2, lon2 = traj[i + 1]
                distance = GeneralUtils.haversine(lat1, lon1, lat2, lon2) if distance_type == 'haversine' else \
                    sqrt((lat1 - lat2) ** 2 + (lon1 - lon2) ** 2)
                total_distance += distance
            values.append(total_distance)
        return values

    @staticmethod
    def get_travel_radius_dist(arrs, min_radius, max_radius, num_bin=10000, distance_type='haversine'):
        values = MetricCalculationUtils.get_travel_radius_values(arrs, distance_type)
        radius_dist, base = SimilarityUtils.arr_to_distribution(values, min_radius, max_radius, num_bin)
        return radius_dist, base

    @staticmethod
    def get_travel_radius_values(arrs, distance_type='haversine'):
        values = []
        for traj in arrs:
            radius = 0
            if len(traj) > 1:
                for i in range(len(traj)):
                    for j in range(i + 1, len(traj)):
                        distance = GeneralUtils.haversine(traj[i][0], traj[i][1], traj[j][0],
                                                          traj[j][1]) if distance_type == 'haversine' else \
                            sqrt((traj[i][0] - traj[j][0]) ** 2 + (traj[i][1] - traj[j][1]) ** 2)
                        if distance > radius:
                            radius = distance
            values.append(radius)
        return values

    @staticmethod
    def get_interval_dist(arrs, min_interval, max_interval, num_bin=10000):
        values = MetricCalculationUtils.get_interval_values(arrs)
        interval_dist, base = SimilarityUtils.arr_to_distribution(values, min_interval, max_interval, num_bin)
        return interval_dist, base

    @staticmethod
    def get_interval_values(arrs):
        values = []
        for traj in arrs:
            for i in range(len(traj) - 1):
                values.append(traj[i + 1] - traj[i])
        return values

    @staticmethod
    def get_duration_dist(arrs, min_duration, max_duration, num_bin=10000):
        values = MetricCalculationUtils.get_duration_values(arrs)
        duration_dist, base = SimilarityUtils.arr_to_distribution(values, min_duration, max_duration, num_bin)
        return duration_dist, base

    @staticmethod
    def get_duration_values(arrs):
        values = []
        for traj in arrs:
            if len(traj) > 0: values.append(traj[-1] - traj[0])
        return values


class PlottingUtils:
    """
    A self-contained toolkit for plotting evaluation results.
    """

    @staticmethod
    def setup_plotting_style():
        color_palette = plt.cm.viridis(np.linspace(0, 1, 10))
        plt.rcParams.update({
            "font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 27,
            "axes.labelsize": 27, "xtick.labelsize": 27, "ytick.labelsize": 27,
            "legend.fontsize": 27, "figure.titlesize": 27, "figure.dpi": 300,
            "figure.constrained_layout.use": True, "lines.linewidth": 4.0, "lines.markersize": 6,
            "axes.linewidth": 4.0, "legend.frameon": False,
            'pdf.fonttype': 42, 'ps.fonttype': 42,
            'axes.prop_cycle': cycler(color=color_palette)
        })

    @staticmethod
    def plot_pdf_cdf(data_dict: Dict[str, np.ndarray], xlabel: str, save_path_prefix: str, bins=100, 
                     x_low=None, x_high=None):
        """
        Plots and saves the PDF and CDF curves for multiple datasets.
        
        Args:
            data_dict: Dictionary mapping dataset names to value arrays
            xlabel: Label for x-axis
            save_path_prefix: Prefix for saved file paths
            bins: Number of bins for histogram
            x_low: Lower bound for x-axis range (if None, uses data minimum)
            x_high: Upper bound for x-axis range (if None, uses data maximum)
        """
        # Define commonly used colors and line styles
        common_colors = [
    "#8D2F25",  # Deep Brick Red  # Dark Plum
    "#CB9475",  # Warm Tan
    "#8CBF87",  # Soft Green
    "#3E608D",  # Dusty Blue
    "#909291",  # Neutral Gray
    "#4E1945",  # Dark Plum
]

        line_styles = ['-', '--', '-.', ':', '--', '-', '-.', ':', '-', '--']
        linewidth = [4, 3, 3, 3, 3, 4, 2]
        
        fig_pdf, ax_pdf = plt.subplots(figsize=(6, 5))
        fig_cdf, ax_cdf = plt.subplots(figsize=(6, 5))

        all_values = np.concatenate(list(data_dict.values()))
        if len(all_values) == 0:
            plt.close(fig_pdf)
            plt.close(fig_cdf)
            print(f"Skipping plot for {xlabel} due to empty data.")
            return

        # Determine x-axis range
        if x_low is None:
            x_low = all_values.min()
        if x_high is None:
            x_high = all_values.max()

        for i, (name, values) in enumerate(data_dict.items()):
            if len(values) == 0: 
                continue
            
            color = common_colors[i % len(common_colors)]
            linestyle = line_styles[i % len(line_styles)]
            width = linewidth[i % len(linewidth)]
            
            # PDF - use all original data, but with specified range for histogram
            if x_low is not None and x_high is not None:
                counts, bin_edges = np.histogram(values, bins=bins, range=(x_low, x_high), density=True)
            else:
                counts, bin_edges = np.histogram(values, bins=bins, density=True)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            ax_pdf.plot(bin_centers, counts, label=name, color=color, linestyle=linestyle, linewidth=width)

            # CDF - use all original values for proper CDF calculation
            sorted_values = np.sort(values)
            yvals = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
            ax_cdf.plot(sorted_values, yvals, label=name, color=color, linestyle=linestyle, linewidth=width)

        for ax, p_type in [(ax_pdf, "PDF"), (ax_cdf, "CDF")]:
            ax.set_xlabel(xlabel)
            ax.set_ylabel(p_type)
            # ax.set_title(f"{p_type} of {xlabel}")
            ax.legend()
            # ax.grid(True, which='both', linestyle='--', linewidth=0.5)
            
            # Set x-axis limits only if specified (for display purposes only)
            if x_low is not None and x_high is not None:
                ax.set_xlim(x_low, x_high)
            
            fig = ax.get_figure()
            fig.savefig(f"{save_path_prefix}_{p_type.lower()}.pdf", bbox_inches="tight", dpi=300)
            plt.close(fig)

    @staticmethod
    def plot_grouped_bar(data_dict: Dict[str, np.ndarray], categories: List[str], xlabel: str, ylabel: str, title: str,
                         save_path: str):
        """
        Generates and saves a grouped bar chart.
        """
        model_names = list(data_dict.keys())
        x = np.arange(len(categories))
        width = 0.8 / len(model_names)  # Adjust bar width based on number of models

        fig, ax = plt.subplots(figsize=(max(10, len(categories) * 1.5), 6))

        for i, (name, values) in enumerate(data_dict.items()):
            offset = (i - (len(model_names) - 1) / 2) * width
            ax.bar(x + offset, values, width, label=name)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, axis='y', linestyle='--', linewidth=0.5)

        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)


class TrajectoryEval(object):
    """
    Evaluation of trajectory generation
    """

    @staticmethod
    def evaluate_syn_GPS_trajs(ori_trajs: List, multi_syn_trajs: List[List], config: Any,
                               model_names: List[str] = None, do_plot: bool = False, output_dir: str = "eval_plots",
                               plot_dist_low: float = None, plot_dist_high: float = None,
                               plot_rad_low: float = None, plot_rad_high: float = None,
                               plot_int_low: float = None, plot_int_high: float = None,
                               plot_dur_low: float = None, plot_dur_high: float = None) -> List[Tuple]:

        if do_plot:
            PlottingUtils.setup_plotting_style()
            if not os.path.exists(output_dir): os.makedirs(output_dir)
        if model_names is None:
            model_names = [f"Model_{i + 1}" for i in range(len(multi_syn_trajs))]

        ori_spatial_trajs, ori_temporal_trajs = [], []
        for traj in ori_trajs:
            spatial_traj, temporal_traj = [], []
            for p in traj:
                temporal_traj.append(p[0])
                spatial_traj.append(p[1:3])
            ori_spatial_trajs.append(spatial_traj)
            ori_temporal_trajs.append(temporal_traj)

        # Pre-calculate distributions and raw values for original data
        ori_distance_values = MetricCalculationUtils.get_travel_distance_values(ori_spatial_trajs,
                                                                                distance_type=config.distance_type)
        _, dist_low, dist_high = GeneralUtils.filter_values_by_quantile(ori_distance_values, config.low_q,
                                                                        config.high_q)
        ori_distance_dist, _ = SimilarityUtils.arr_to_distribution(ori_distance_values, dist_low, dist_high,
                                                                   config.num_bin)

        ori_radius_values = MetricCalculationUtils.get_travel_radius_values(ori_spatial_trajs,
                                                                            distance_type=config.distance_type)
        _, rad_low, rad_high = GeneralUtils.filter_values_by_quantile(ori_radius_values, config.low_q, config.high_q)
        ori_radius_dist, _ = SimilarityUtils.arr_to_distribution(ori_radius_values, rad_low, rad_high, config.num_bin)

        ori_interval_values = MetricCalculationUtils.get_interval_values(ori_temporal_trajs)
        _, int_low, int_high = GeneralUtils.filter_values_by_quantile(ori_interval_values, config.low_q, config.high_q)
        ori_interval_dist, _ = SimilarityUtils.arr_to_distribution(ori_interval_values, int_low, int_high,
                                                                   config.num_bin)

        ori_duration_values = MetricCalculationUtils.get_duration_values(ori_temporal_trajs)
        _, dur_low, dur_high = GeneralUtils.filter_values_by_quantile(ori_duration_values, config.low_q, config.high_q)
        ori_duration_dist, _ = SimilarityUtils.arr_to_distribution(ori_duration_values, dur_low, dur_high,
                                                                   config.num_bin)

        ori_length_values = MetricCalculationUtils.get_length_loc_values(ori_temporal_trajs)
        _, _, len_high_value = GeneralUtils.filter_values_by_quantile(ori_length_values, config.low_q, config.high_q)
        len_high_value = int(len_high_value) if len_high_value > 0 else 1
        ori_length_dist = MetricCalculationUtils.get_length_loc_dist(ori_temporal_trajs, len_high_value)

        all_results = []
        # Store all synthetic values for plotting
        all_syn_distance_values, all_syn_radius_values, all_syn_interval_values, all_syn_duration_values, all_syn_length_values = [], [], [], [], []

        for syn_trajs in multi_syn_trajs:
            syn_spatial_trajs, syn_temporal_trajs = [], []
            for traj in syn_trajs:
                spatial_traj, temporal_traj = [], []
                for p in traj:
                    temporal_traj.append(p[0])
                    spatial_traj.append(p[1:3])
                syn_spatial_trajs.append(spatial_traj)
                syn_temporal_trajs.append(temporal_traj)

            syn_distance_dist, _ = MetricCalculationUtils.get_travel_distance_dist(syn_spatial_trajs, dist_low,
                                                                                   dist_high, config.num_bin)
            distance_js = SimilarityUtils.get_js_divergence(ori_distance_dist, syn_distance_dist)

            syn_radius_dist, _ = MetricCalculationUtils.get_travel_radius_dist(syn_spatial_trajs, rad_low, rad_high,
                                                                               config.num_bin)
            radius_js = SimilarityUtils.get_js_divergence(ori_radius_dist, syn_radius_dist)

            syn_interval_dist, _ = MetricCalculationUtils.get_interval_dist(syn_temporal_trajs, int_low, int_high,
                                                                            config.num_bin)
            interval_js = SimilarityUtils.get_js_divergence(ori_interval_dist, syn_interval_dist)

            syn_duration_dist, _ = MetricCalculationUtils.get_duration_dist(syn_temporal_trajs, dur_low, dur_high,
                                                                            config.num_bin)
            duration_js = SimilarityUtils.get_js_divergence(ori_duration_dist, syn_duration_dist)

            syn_length_dist = MetricCalculationUtils.get_length_loc_dist(syn_temporal_trajs, len_high_value)
            length_js = SimilarityUtils.get_js_divergence(ori_length_dist, syn_length_dist)

            all_results.append((distance_js, radius_js, interval_js, duration_js, length_js))

            if do_plot:
                all_syn_distance_values.append(MetricCalculationUtils.get_travel_distance_values(syn_spatial_trajs,
                                                                                                 distance_type=config.distance_type))
                all_syn_radius_values.append(MetricCalculationUtils.get_travel_radius_values(syn_spatial_trajs,
                                                                                             distance_type=config.distance_type))
                all_syn_interval_values.append(MetricCalculationUtils.get_interval_values(syn_temporal_trajs))
                all_syn_duration_values.append(MetricCalculationUtils.get_duration_values(syn_temporal_trajs))
                all_syn_length_values.append(MetricCalculationUtils.get_length_loc_values(syn_temporal_trajs))

        if do_plot:
            plot_data = {
                'Distance': (ori_distance_values, all_syn_distance_values),
                'Radius': (ori_radius_values, all_syn_radius_values),
                'Interval': (ori_interval_values, all_syn_interval_values),
                'Duration': (ori_duration_values, all_syn_duration_values),
                'Length': (ori_length_values, all_syn_length_values)
            }
            for name, (ori_vals, syn_vals_list) in plot_data.items():
                data_dict = {'Real': np.array(ori_vals)}
                for i, syn_vals in enumerate(syn_vals_list):
                    data_dict[model_names[i]] = np.array(syn_vals)
                
                # Use appropriate quantile-based ranges for x-axis (for plotting only)
                if name == 'Distance':
                    x_low = plot_dist_low if plot_dist_low is not None else dist_low
                    x_high = plot_dist_high if plot_dist_high is not None else dist_high
                    PlottingUtils.plot_pdf_cdf(data_dict, name, os.path.join(output_dir, f"gps_{name.lower()}"), x_low=x_low, x_high=x_high)
                elif name == 'Radius':
                    x_low = plot_rad_low if plot_rad_low is not None else rad_low
                    x_high = plot_rad_high if plot_rad_high is not None else rad_high
                    PlottingUtils.plot_pdf_cdf(data_dict, name, os.path.join(output_dir, f"gps_{name.lower()}"), x_low=x_low, x_high=x_high)
                elif name == 'Interval':
                    x_low = plot_int_low if plot_int_low is not None else int_low
                    x_high = plot_int_high if plot_int_high is not None else int_high
                    PlottingUtils.plot_pdf_cdf(data_dict, name, os.path.join(output_dir, f"gps_{name.lower()}"), x_low=x_low, x_high=x_high)
                elif name == 'Duration':
                    x_low = plot_dur_low if plot_dur_low is not None else dur_low
                    x_high = plot_dur_high if plot_dur_high is not None else dur_high
                    PlottingUtils.plot_pdf_cdf(data_dict, name, os.path.join(output_dir, f"gps_{name.lower()}"), x_low=x_low, x_high=x_high)
                else:  # Length
                    PlottingUtils.plot_pdf_cdf(data_dict, name, os.path.join(output_dir, f"gps_{name.lower()}"))

        return all_results

    @staticmethod
    def evaluate_asyn_checkIn_trajs(ori_trajs: List, multi_syn_trajs: List[List], poi_profile: dict, config: Any,
                                    model_names: List[str] = None, do_plot: bool = False, top_k: int = 100,
                                    output_dir: str = "eval_plots",
                                    plot_dist_low: int = None, plot_dist_high: int = None,
                                    plot_rad_low: int = None, plot_rad_high: int = None,
                                    plot_int_low: int = None, plot_int_high: int = None,
                                    plot_dur_low: int = None, plot_dur_high: int = None,
                                    plot_len_low: int = None, plot_len_high: int = None
                                    ) -> List[Tuple]:

        if do_plot:
            PlottingUtils.setup_plotting_style()
            if not os.path.exists(output_dir): os.makedirs(output_dir)
        if model_names is None:
            model_names = [f"Model_{i + 1}" for i in range(len(multi_syn_trajs))]

        ori_spatial_trajs, ori_poi_trajs, ori_temporal_trajs = [], [], []
        for traj in ori_trajs:
            spatial_traj, temporal_traj, poi_traj = [], [], []
            for p in traj:
                spatial_traj.append(poi_profile[p[0]][0:2])
                temporal_traj.append(p[1])
                poi_traj.append(p[0])
            ori_spatial_trajs.append(spatial_traj)
            ori_temporal_trajs.append(temporal_traj)
            ori_poi_trajs.append(poi_traj)

        # Pre-calculate distributions and raw values for original data
        ori_distance_values = MetricCalculationUtils.get_travel_distance_values(ori_spatial_trajs,
                                                                                distance_type=config.distance_type)
        _, dist_low, dist_high = GeneralUtils.filter_values_by_quantile(ori_distance_values, config.low_q,
                                                                        config.high_q)
        ori_distance_dist, _ = SimilarityUtils.arr_to_distribution(ori_distance_values, dist_low, dist_high,
                                                                   config.num_bin)

        ori_radius_values = MetricCalculationUtils.get_travel_radius_values(ori_spatial_trajs,
                                                                            distance_type=config.distance_type)
        _, rad_low, rad_high = GeneralUtils.filter_values_by_quantile(ori_radius_values, config.low_q, config.high_q)
        ori_radius_dist, _ = SimilarityUtils.arr_to_distribution(ori_radius_values, rad_low, rad_high, config.num_bin)

        ori_start_dist = MetricCalculationUtils.get_start_loc_dist(ori_poi_trajs, len(poi_profile))
        ori_end_dist = MetricCalculationUtils.get_end_loc_dist(ori_poi_trajs, len(poi_profile))

        ori_interval_values = MetricCalculationUtils.get_interval_values(ori_temporal_trajs)
        _, int_low, int_high = GeneralUtils.filter_values_by_quantile(ori_interval_values, config.low_q, config.high_q)
        ori_interval_dist, _ = SimilarityUtils.arr_to_distribution(ori_interval_values, int_low, int_high,
                                                                   config.num_bin)

        ori_duration_values = MetricCalculationUtils.get_duration_values(ori_temporal_trajs)
        _, dur_low, dur_high = GeneralUtils.filter_values_by_quantile(ori_duration_values, config.low_q, config.high_q)
        ori_duration_dist, _ = SimilarityUtils.arr_to_distribution(ori_duration_values, dur_low, dur_high,
                                                                   config.num_bin)

        ori_density_dist = MetricCalculationUtils.get_density_loc_dist(ori_poi_trajs, len(poi_profile))

        ori_length_values = MetricCalculationUtils.get_length_loc_values(ori_poi_trajs)
        _, _, len_high_value = GeneralUtils.filter_values_by_quantile(ori_length_values, config.low_q, config.high_q)
        len_high_value = int(len_high_value) if len_high_value > 0 else 1
        ori_length_dist = MetricCalculationUtils.get_length_loc_dist(ori_poi_trajs, len_high_value)

        all_results = []
        # Store all synthetic values and distributions for plotting
        all_syn_distance_values, all_syn_radius_values, all_syn_interval_values, all_syn_duration_values, all_syn_length_values = [], [], [], [], []
        all_syn_start_dists, all_syn_end_dists, all_syn_density_dists = [], [], []

        for syn_trajs in multi_syn_trajs:
            syn_spatial_trajs, syn_poi_trajs, syn_temporal_trajs = [], [], []
            for traj in syn_trajs:
                spatial_traj, temporal_traj, poi_traj = [], [], []
                for p in traj:
                    spatial_traj.append(poi_profile[p[0]][0:2])
                    temporal_traj.append(p[1])
                    poi_traj.append(p[0])
                syn_spatial_trajs.append(spatial_traj)
                syn_temporal_trajs.append(temporal_traj)
                syn_poi_trajs.append(poi_traj)

            syn_distance_dist, _ = MetricCalculationUtils.get_travel_distance_dist(syn_spatial_trajs, dist_low,
                                                                                   dist_high, config.num_bin)
            distance_js = SimilarityUtils.get_js_divergence(ori_distance_dist, syn_distance_dist)

            syn_radius_dist, _ = MetricCalculationUtils.get_travel_radius_dist(syn_spatial_trajs, rad_low, rad_high,
                                                                               config.num_bin)
            radius_js = SimilarityUtils.get_js_divergence(ori_radius_dist, syn_radius_dist)

            syn_start_dist = MetricCalculationUtils.get_start_loc_dist(syn_poi_trajs, len(poi_profile))
            start_js = SimilarityUtils.get_js_divergence(ori_start_dist, syn_start_dist)

            syn_end_dist = MetricCalculationUtils.get_end_loc_dist(syn_poi_trajs, len(poi_profile))
            end_js = SimilarityUtils.get_js_divergence(ori_end_dist, syn_end_dist)

            syn_interval_dist, _ = MetricCalculationUtils.get_interval_dist(syn_temporal_trajs, int_low, int_high,
                                                                            config.num_bin)
            interval_js = SimilarityUtils.get_js_divergence(ori_interval_dist, syn_interval_dist)

            syn_duration_dist, _ = MetricCalculationUtils.get_duration_dist(syn_temporal_trajs, dur_low, dur_high,
                                                                            config.num_bin)
            duration_js = SimilarityUtils.get_js_divergence(ori_duration_dist, syn_duration_dist)

            syn_density_dist = MetricCalculationUtils.get_density_loc_dist(syn_poi_trajs, len(poi_profile))
            density_js = SimilarityUtils.get_js_divergence(ori_density_dist, syn_density_dist)

            syn_length_dist = MetricCalculationUtils.get_length_loc_dist(syn_poi_trajs, len_high_value)
            length_js = SimilarityUtils.get_js_divergence(ori_length_dist, syn_length_dist)

            all_results.append(
                (distance_js, radius_js, start_js, end_js, interval_js, duration_js, density_js, length_js))

            if do_plot:
                all_syn_distance_values.append(MetricCalculationUtils.get_travel_distance_values(syn_spatial_trajs,
                                                                                                 distance_type=config.distance_type))
                all_syn_radius_values.append(MetricCalculationUtils.get_travel_radius_values(syn_spatial_trajs,
                                                                                             distance_type=config.distance_type))
                all_syn_interval_values.append(MetricCalculationUtils.get_interval_values(syn_temporal_trajs))
                all_syn_duration_values.append(MetricCalculationUtils.get_duration_values(syn_temporal_trajs))
                all_syn_length_values.append(MetricCalculationUtils.get_length_loc_values(syn_poi_trajs))
                all_syn_start_dists.append(syn_start_dist)
                all_syn_end_dists.append(syn_end_dist)
                all_syn_density_dists.append(syn_density_dist)

        if do_plot:
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            # Plot continuous value distributions
            plot_data = {
                'Distance': (ori_distance_values, all_syn_distance_values),
                'Radius': (ori_radius_values, all_syn_radius_values),
                'Interval': (ori_interval_values, all_syn_interval_values),
                'Duration': (ori_duration_values, all_syn_duration_values),
                'Length': (ori_length_values, all_syn_length_values)
            }
            for name, (ori_vals, syn_vals_list) in plot_data.items():
                data_dict = {'Real': np.array(ori_vals)}
                for i, syn_vals in enumerate(syn_vals_list):
                    data_dict[model_names[i]] = np.array(syn_vals)
                
                # Use appropriate quantile-based ranges for x-axis (for plotting only)
                if name == 'Distance':
                    x_low = plot_dist_low if plot_dist_low is not None else dist_low
                    x_high = plot_dist_high if plot_dist_high is not None else dist_high
                    PlottingUtils.plot_pdf_cdf(data_dict, name+'(km)', os.path.join(output_dir, f"checkin_{name.lower()}"), x_low=x_low, x_high=x_high)
                elif name == 'Radius':
                    x_low = plot_rad_low if plot_rad_low is not None else rad_low
                    x_high = plot_rad_high if plot_rad_high is not None else rad_high
                    PlottingUtils.plot_pdf_cdf(data_dict, name+'(km)', os.path.join(output_dir, f"checkin_{name.lower()}"), x_low=x_low, x_high=x_high)
                elif name == 'Interval':
                    x_low = plot_int_low if plot_int_low is not None else int_low
                    x_high = plot_int_high if plot_int_high is not None else int_high
                    PlottingUtils.plot_pdf_cdf(data_dict, name+'(hours)', os.path.join(output_dir, f"checkin_{name.lower()}"), x_low=x_low, x_high=x_high)
                elif name == 'Duration':
                    x_low = plot_dur_low if plot_dur_low is not None else dur_low
                    x_high = plot_dur_high if plot_dur_high is not None else dur_high
                    PlottingUtils.plot_pdf_cdf(data_dict, name+'(hours)', os.path.join(output_dir, f"checkin_{name.lower()}"), x_low=x_low, x_high=x_high)
                else:  # Length
                    x_low = plot_len_low if plot_len_low is not None else len_low
                    x_high = plot_len_high if plot_len_high is not None else len_high
                    PlottingUtils.plot_pdf_cdf(data_dict, name, os.path.join(output_dir, f"checkin_{name.lower()}"), x_low=x_low, x_high=x_high)

            # Plot discrete POI distributions (Top-K)
            # Use overall density to find top K POIs
            top_k_indices = GeneralUtils.get_top_k_indices(ori_density_dist, top_k)

            # Start POI
            start_plot_data = {'Real': ori_start_dist[top_k_indices]}
            for i, syn_dist in enumerate(all_syn_start_dists):
                start_plot_data[model_names[i]] = syn_dist[top_k_indices]
            PlottingUtils.plot_pdf_cdf(start_plot_data, f"Top-{top_k} POI Rank", 
                                       os.path.join(output_dir, "checkin_start_poi"))

            # End POI
            end_plot_data = {'Real': ori_end_dist[top_k_indices]}
            for i, syn_dist in enumerate(all_syn_end_dists):
                end_plot_data[model_names[i]] = syn_dist[top_k_indices]
            PlottingUtils.plot_pdf_cdf(end_plot_data, f"Top-{top_k} POI Rank", 
                                       os.path.join(output_dir, "checkin_end_poi"))

            # Density - plot rank vs density curve
            fig, ax = plt.subplots(figsize=(8, 6))
            # common_colors = ['#332288', '#88CCEE', '#CC6677', '#DDCC77','#44AA99', '#AA4499', '#117733', '#999933', '#882255', '#661100', '#6699CC']
            common_colors = [
    "#8D2F25",  # Deep Brick Red  # Dark Plum
    "#CB9475",  # Warm Tan
    "#8CBF87",  # Soft Green
    "#3E608D",  # Dusty Blue
    "#909291",  # Neutral Gray
    "#4E1945",  # Dark Plum
]


            line_styles = ['-', '--', '-.', ':', '--', '-', '-.', ':', '-', '--']
            linewidths = [3, 2, 2, 2, 2, 3, ]

            # Plot density values for top-k POIs
            prob_data = [ori_density_dist[top_k_indices]] + [syn_dist[top_k_indices] for syn_dist in all_syn_density_dists]
            names = ['Real'] + model_names
            
            for i, (name, density_values) in enumerate(zip(names, prob_data)):
                color = common_colors[i % len(common_colors)]
                linestyle = line_styles[i % len(line_styles)]
                linewidth = linewidths[i % len(linewidths)]
                x_values = np.arange(1, len(density_values) + 1)  # POI ranks: 1, 2, 3, ..., k
                ax.plot(x_values, density_values, label=name, color=color, linestyle=linestyle, linewidth=linewidth)
            
            ax.set_xlabel(f"Top-{top_k} POI Rank")
            ax.set_ylabel("Density (Probability)")
            ax.legend()
            ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
            ax.set_xticks(np.arange(1, top_k + 1, max(1, top_k // 10)))
            fig.savefig(os.path.join(output_dir, "checkin_poi_density.pdf"), bbox_inches="tight", dpi=300)
            plt.close(fig)

        return all_results


if __name__ == '__main__':
    # --- Example Usage ---
    # Create a dummy config object
    Config = type('Config', (object,), {
        'distance_type': 'haversine', 'low_q': 0.01, 'high_q': 0.99, 'num_bin': 50
    })()

    # --- Check-In Trajectory Evaluation Example with Plotting ---
    print("--- Running Check-In Evaluation Example with Plotting ---")
    num_pois = 50
    poi_profile_main = {i: (np.random.uniform(30, 40), np.random.uniform(110, 120), 0) for i in range(num_pois)}

    # Generate dummy original data
    ori_trajs_main = []
    for _ in range(100):
        traj_len = np.random.randint(5, 15)
        last_time = 0
        traj = []
        for i in range(traj_len):
            poi_id = np.random.randint(0, num_pois)
            time = last_time + np.random.randint(60, 3600)
            traj.append([poi_id, time])
            last_time = time
        ori_trajs_main.append(traj)

    # Generate dummy synthetic data for two models
    syn_trajs_model1 = []
    for _ in range(100):
        traj_len = np.random.randint(4, 12)  # Slightly different length
        last_time = 0
        traj = []
        for i in range(traj_len):
            # Model 1 prefers lower POI IDs
            poi_id = np.random.randint(0, num_pois // 2)
            time = last_time + np.random.randint(80, 4000)  # Slightly different interval
            traj.append([poi_id, time])
            last_time = time
        syn_trajs_model1.append(traj)

    syn_trajs_model2 = []
    for _ in range(100):
        traj_len = np.random.randint(6, 18)  # Slightly different length
        last_time = 0
        traj = []
        for i in range(traj_len):
            # Model 2 prefers higher POI IDs
            poi_id = np.random.randint(num_pois // 2, num_pois)
            time = last_time + np.random.randint(50, 2000)  # Slightly different interval
            traj.append([poi_id, time])
            last_time = time
        syn_trajs_model2.append(traj)

    checkin_results = TrajectoryEval.evaluate_asyn_checkIn_trajs(
        ori_trajs=ori_trajs_main,
        multi_syn_trajs=[syn_trajs_model1, syn_trajs_model2],
        poi_profile=poi_profile_main,
        config=Config,
        model_names=["GoodGAN", "TrajVAE"],  # Naming the models
        do_plot=True,
        top_k=10,
        output_dir="checkin_evaluation_plots"
    )

    print("\nCheck-In Evaluation Results (JSD):")
    for i, res in enumerate(checkin_results):
        print(f"  Model '{'GoodGAN' if i == 0 else 'TrajVAE'}':")
        print(f"    Distance: {res[0]:.4f}, Radius: {res[1]:.4f}, Start POI: {res[2]:.4f}, End POI: {res[3]:.4f}")
        print(f"    Interval: {res[4]:.4f}, Duration: {res[5]:.4f}, Density: {res[6]:.4f}, Length: {res[7]:.4f}")

    print("\nPlots have been saved to the 'checkin_evaluation_plots' directory.")
