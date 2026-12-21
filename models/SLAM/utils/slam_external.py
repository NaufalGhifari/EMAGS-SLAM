import math
import numpy as np
import torch

from models.gaussian_slam.gaussian_splatting.utils.general_utils import build_rotation
from models.gaussian_slam.gaussian_splatting.utils.image_utils import psnr as calc_psnr


def compute_next_campos(
    pose: np.ndarray,
    action: int,
    forward_step_size: float,
    turn_angle: float,
) -> np.ndarray:
    """Roll out a 4x4 OpenCV/MonoGS camera-to-world pose by one discrete Habitat action.

    Coordinate convention (after applying `habitat_transform = diag(1, -1, -1, 1)`):
      - +X_cam: right
      - +Y_cam: down  (-Y_world)
      - +Z_cam: forward (-Z_world in Habitat OpenGL)

    Habitat discrete action IDs:
      - 1: move_forward (+forward_step_size along +Z_cam)
      - 2: turn_left    (+turn_angle CCW about +Y_world == -turn_angle about +Y_cam)
      - 3: turn_right   (-turn_angle CW about +Y_world  == +turn_angle about +Y_cam)
    """
    is_tensor = isinstance(pose, torch.Tensor)
    pose_np = pose.detach().cpu().numpy() if is_tensor else np.asarray(pose, dtype=np.float64)

    rel = np.eye(4, dtype=pose_np.dtype)
    if action == 1:
        rel[2, 3] = forward_step_size
    elif action == 2:
        theta = math.radians(-turn_angle)
        c, s = math.cos(theta), math.sin(theta)
        rel[0, 0] = c
        rel[0, 2] = s
        rel[2, 0] = -s
        rel[2, 2] = c
    elif action == 3:
        theta = math.radians(turn_angle)
        c, s = math.cos(theta), math.sin(theta)
        rel[0, 0] = c
        rel[0, 2] = s
        rel[2, 0] = -s
        rel[2, 2] = c

    next_pose = pose_np @ rel
    if is_tensor:
        return torch.from_numpy(next_pose).to(device=pose.device, dtype=pose.dtype)
    return next_pose


__all__ = ["build_rotation", "calc_psnr", "compute_next_campos"]
