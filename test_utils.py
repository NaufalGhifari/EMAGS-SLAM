import numpy as np
import quaternion
from scipy.spatial.transform import Rotation as SciR
import habitat_sim
from habitat.utils.visualizations import maps


_HABITAT_TRANSFORM = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def set_agent_state(sim, pose):
    """Set Habitat agent pose from either a 7D [x, y, z, qw, qx, qy, qz] vector
    or a 4x4 OpenCV/MonoGS camera-to-world (c2w) transformation matrix.
    """
    pose_np = np.asarray(pose, dtype=np.float64)

    if pose_np.shape == (4, 4):
        # Convert OpenCV/MonoGS c2w back to Habitat OpenGL camera extrinsics
        c2w_gl = pose_np @ _HABITAT_TRANSFORM
        cam_pos = c2w_gl[:3, 3]
        rot_xyzw = SciR.from_matrix(c2w_gl[:3, :3]).as_quat()  # (x, y, z, w)
        rot_q = np.quaternion(rot_xyzw[3], rot_xyzw[0], rot_xyzw[1], rot_xyzw[2])

        # Compensate for RGB sensor mounting offset above the agent body base
        cur_state = sim.get_agent_state()
        if "rgb" in cur_state.sensor_states:
            sensor_y_offset = float(
                cur_state.sensor_states["rgb"].position[1] - cur_state.position[1]
            )
        else:
            sensor_y_offset = 0.0
        agent_pos = np.array(
            [cam_pos[0], cam_pos[1] - sensor_y_offset, cam_pos[2]], dtype=np.float32
        )
    elif pose_np.ndim == 1 and pose_np.shape[0] == 7:
        # [x, y, z, qw, qx, qy, qz] (matches tester.py:uniform_rand_poses)
        agent_pos = pose_np[:3].astype(np.float32)
        rot_q = np.quaternion(pose_np[3], pose_np[4], pose_np[5], pose_np[6])
    else:
        raise ValueError(f"Unsupported pose shape for set_agent_state: {pose_np.shape}")

    agent_state = habitat_sim.AgentState(position=agent_pos, rotation=rot_q)
    sim.agents[0].set_state(agent_state, infer_sensor_states=True)


def draw_map(sim, agent_height, meter_per_pixel=0.05, use_sim=False, map_res=None):
    """Build top-down semantic navigability map and colorized RGB visualization."""
    if use_sim:
        semantic_map = maps.get_topdown_map_from_sim(
            sim,
            map_resolution=map_res if map_res is not None else 768,
            draw_border=True,
            meters_per_pixel=None,
            agent_id=0,
        )
    else:
        semantic_map = maps.get_topdown_map(
            sim.pathfinder,
            height=float(agent_height),
            meters_per_pixel=float(meter_per_pixel),
        )
    top_down_map = maps.colorize_topdown_map(semantic_map)
    return top_down_map, semantic_map
