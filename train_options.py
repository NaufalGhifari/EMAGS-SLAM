import argparse


class TrainOptions:
    """CLI option parser matching Jiang et al. (AG-SLAM) / UPEN entrypoints."""

    def __init__(self):
        self.parser = argparse.ArgumentParser(description="AG-SLAM / EMAGS-SLAM Runner")

        # Core run & config options
        self.parser.add_argument("--name", type=str, default="agslam_exp")
        self.parser.add_argument("--slam_config", type=str, required=True, help="Path to YAML SLAM/policy config")
        self.parser.add_argument("--log_dir", type=str, default="logs/")
        self.parser.add_argument("--root_path", type=str, default="/data/", help="Root directory containing Habitat data/")
        self.parser.add_argument("--scenes_list", nargs="+", default=["2azQ1b91cZZ"], help="List of scene IDs")
        self.parser.add_argument("--gpu_capacity", type=int, default=1)
        self.parser.add_argument("--debug", action="store_true", default=False)
        self.parser.add_argument(
            "--resume_dir",
            type=str,
            default="",
            help="Optional existing run directory to resume from checkpoints instead of creating a new timestamped folder",
        )
        self.parser.add_argument(
            "--record_replay",
            action="store_true",
            default=False,
            help="Record an interactive 3D Rerun replay (<run_dir>/replay.rrd) during exploration",
        )
        self.parser.add_argument(
            "--replay_map_every",
            type=int,
            default=10,
            help="Log 3DGS map point-cloud snapshot to replay.rrd every N steps (default: 10)",
        )
        self.parser.add_argument(
            "--replay_max_points",
            type=int,
            default=150000,
            help="Maximum 3DGS points per snapshot in replay.rrd (default: 150000)",
        )

        # Dataset & Habitat config options
        self.parser.add_argument("--dataset_type", type=str, default="gibson", choices=["mp3d", "gibson", "replica", "hm3d"])
        self.parser.add_argument("--scenes_dir", type=str, default="gibson/", help="Subdirectory under data/scene_datasets/")
        self.parser.add_argument("--split", type=str, default="val", choices=["val", "test", "train"])
        self.parser.add_argument("--test_set", type=str, default="v1")
        self.parser.add_argument("--config_val_file", type=str, default="configs/my_pointnav_mp3d_val.yaml")
        self.parser.add_argument("--config_val_file_noisy", type=str, default="configs/my_pointnav_mp3d_val_noisy.yaml")
        self.parser.add_argument("--config_test_file", type=str, default="configs/my_pointnav_mp3d_val.yaml")
        self.parser.add_argument("--config_test_file_noisy", type=str, default="configs/my_pointnav_mp3d_val_noisy.yaml")
        self.parser.add_argument("--dataset_percentage", type=float, default=1.0)
        self.parser.add_argument("--stored_episodes_dir", type=str, default="")

        # Simulation / episode / noise options (overridden by slam_config where applicable)
        self.parser.add_argument("--max_steps", type=int, default=500)
        self.parser.add_argument("--img_size", type=int, default=256)
        self.parser.add_argument("--forward_step_size", type=float, default=0.15)
        self.parser.add_argument("--turn_angle", type=float, default=10.0)
        self.parser.add_argument("--occupancy_height_thresh", type=float, default=-1.0)
        self.parser.add_argument("--noisy_actions", action="store_true", default=False)
        self.parser.add_argument("--noisy_pose", action="store_true", default=False)
        self.parser.add_argument("--noise_level", type=float, default=1.0)

        # Legacy UPEN / dataloader compatibility options
        self.parser.add_argument("--ensemble_dir", type=str, default="ckpt/")
        self.parser.add_argument("--ensemble_size", type=int, default=4)
        self.parser.add_argument("--local_policy_model", type=str, default="4plus")
        self.parser.add_argument("--n_spatial_classes", type=int, default=3)
        self.parser.add_argument("--grid_dim", type=int, default=384)
        self.parser.add_argument("--cell_size", type=float, default=0.1)
        self.parser.add_argument("--crop_size", type=int, default=64)
        self.parser.add_argument("--episode_len", type=int, default=20)
        self.parser.add_argument("--truncate_ep", action="store_true", default=False)
        self.parser.add_argument("--with_rrt_planning", action="store_true", default=False)
        self.parser.add_argument("--goal_sample_rate", type=int, default=20)

    def parse_args(self, args=None):
        return self.parser.parse_args(args)
