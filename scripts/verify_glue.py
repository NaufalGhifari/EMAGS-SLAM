#!/usr/bin/env python3
"""Verify restored vanilla glue modules and test kinematics/state helpers against Habitat-Sim.

Usage (inside Docker container):
  # 1. Fast import & algebra check (no scene required):
  python scripts/verify_glue.py

  # 2. Full Habitat-Sim oracle verification (requires any .glb scene):
  python scripts/verify_glue.py --scene /data/data/scene_datasets/gibson/Cantwell.glb
"""
import argparse
import os
import sys
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)


def check_imports():
    print("[1/3] Checking imports...")
    import train_options
    import trainer
    import cluster_manager
    import test_utils
    from models.SLAM.utils.slam_external import build_rotation, calc_psnr, compute_next_campos
    import tester  # noqa: F401
    import diff_eig  # noqa: F401
    from models.gaussian_slam.gaussian_splatting.gaussian_renderer import HAS_RENDER_VAR

    opts = train_options.TrainOptions().parse_args(["--slam_config", "configs/vlm_fs1.yml"])
    assert opts.slam_config == "configs/vlm_fs1.yml"
    assert cluster_manager.ClusterStateManager().should_exit() is False
    print(f"  OK! (HAS_RENDER_VAR={HAS_RENDER_VAR}, diff_eig={diff_eig.__file__})")


def check_algebra():
    print("[2/3] Checking compute_next_campos algebra...")
    from models.SLAM.utils.slam_external import compute_next_campos

    # Start facing -Z_world (Habitat identity), converted to OpenCV c2w
    c2w = np.diag([1.0, -1.0, -1.0, 1.0])
    # Action 1: move forward by 0.25m -> -Z_world
    p_fwd = compute_next_campos(c2w, 1, 0.25, 10.0)
    assert np.allclose(p_fwd[:3, 3], [0.0, 0.0, -0.25], atol=1e-6), f"Unexpected fwd pos: {p_fwd[:3, 3]}"
    # Action 2 then Action 3 should cancel out
    p_lr = compute_next_campos(compute_next_campos(c2w, 2, 0.25, 15.0), 3, 0.25, 15.0)
    assert np.allclose(p_lr, c2w, atol=1e-6), "Turn left + turn right did not cancel"
    # Action 2 (turn left 90 deg from -Z_world) should face -X_world
    p_left90 = compute_next_campos(c2w, 2, 0.25, 90.0)
    assert np.allclose(p_left90[:3, 2], [-1.0, 0.0, 0.0], atol=1e-6), f"Unexpected left90 fwd: {p_left90[:3, 2]}"
    # Action 3 (turn right 90 deg from -Z_world) should face +X_world
    p_right90 = compute_next_campos(c2w, 3, 0.25, 90.0)
    assert np.allclose(p_right90[:3, 2], [1.0, 0.0, 0.0], atol=1e-6), f"Unexpected right90 fwd: {p_right90[:3, 2]}"
    print("  OK!")


def check_habitat_oracle(scene_path: str):
    print(f"[3/3] Checking Habitat-Sim oracle on {scene_path}...")
    import habitat
    from omegaconf import OmegaConf
    import datasets.util.utils as utils
    from models.SLAM.utils.slam_external import compute_next_campos
    from test_utils import set_agent_state, draw_map
    from visualization.habitat_viz import HabitatVisualizer

    habitat_transform = np.diag([1.0, -1.0, -1.0, 1.0])
    step_size = 0.05
    turn_angle = 10

    cfg = habitat.get_config("configs/my_pointnav_mp3d_val.yaml")
    OmegaConf.set_readonly(cfg, False)
    cfg.habitat.dataset.type = ""
    cfg.habitat.simulator.scene = scene_path
    cfg.habitat.simulator.forward_step_size = step_size
    cfg.habitat.simulator.turn_angle = turn_angle
    OmegaConf.set_readonly(cfg, True)

    env = habitat.Env(config=cfg)
    sim = env.sim
    sim.reset()

    # Check compute_next_campos against real Habitat sim.step(action)
    for action_id, name in [(2, "turn_left"), (3, "turn_right"), (1, "move_forward")]:
        c2w_before = utils.get_cam_transform(sim.get_agent_state()) @ habitat_transform
        pred_c2w = compute_next_campos(c2w_before, action_id, step_size, float(turn_angle))
        sim.step(action_id)
        actual_c2w = utils.get_cam_transform(sim.get_agent_state()) @ habitat_transform
        err = np.max(np.abs(pred_c2w - actual_c2w))
        if action_id == 1 and np.linalg.norm(actual_c2w[:3, 3] - c2w_before[:3, 3]) < 1e-4:
            print(f"  NOTE: agent blocked by wall during move_forward check; skipping fwd assert")
        elif action_id == 1:
            # Habitat's navmesh snaps agent Y to sloped/uneven photogrammetry floors;
            # verify rotation + horizontal XZ strictly and allow small vertical floor snap.
            rot_err = np.max(np.abs(pred_c2w[:3, :3] - actual_c2w[:3, :3]))
            xz_err = np.max(np.abs(pred_c2w[[0, 2], 3] - actual_c2w[[0, 2], 3]))
            y_err = abs(float(pred_c2w[1, 3] - actual_c2w[1, 3]))
            assert rot_err < 1e-4 and xz_err < 1e-4 and y_err < 0.02, (
                f"{name} mismatch! rot_err={rot_err}, xz_err={xz_err}, y_err={y_err}\n"
                f"pred:\n{pred_c2w}\nactual:\n{actual_c2w}"
            )
            print(f"  compute_next_campos({name}): rot_err={rot_err:.2e}, xz_err={xz_err:.2e}, y_snap={y_err:.2e} OK")
        else:
            assert err < 1e-4, f"{name} mismatch! max_err={err}\npred:\n{pred_c2w}\nactual:\n{actual_c2w}"
            print(f"  compute_next_campos({name}): max_err={err:.2e} OK")

    # Check set_agent_state 4x4 round-trip
    target_c2w = utils.get_cam_transform(sim.get_agent_state()) @ habitat_transform
    sim.step(2)
    set_agent_state(sim, target_c2w)
    restored_c2w = utils.get_cam_transform(sim.get_agent_state()) @ habitat_transform
    err_4x4 = np.max(np.abs(target_c2w - restored_c2w))
    assert err_4x4 < 1e-4, f"set_agent_state(4x4) mismatch! max_err={err_4x4}"
    print(f"  set_agent_state(4x4) round-trip: max_err={err_4x4:.2e} OK")

    # Check set_agent_state 7D [x, y, z, qw, qx, qy, qz]
    st = sim.get_agent_state()
    vec7 = np.array([
        st.position[0], st.position[1], st.position[2],
        st.rotation.w, st.rotation.x, st.rotation.y, st.rotation.z,
    ])
    sim.step(3)
    set_agent_state(sim, vec7)
    st2 = sim.get_agent_state()
    pos_err = np.max(np.abs(st2.position - st.position))
    assert pos_err < 1e-4, f"set_agent_state(7D) pos mismatch: {pos_err}"
    print(f"  set_agent_state(7D) round-trip: pos_err={pos_err:.2e} OK")

    # Check draw_map shape compatibility with HabitatVisualizer.fow_mask
    vis = HabitatVisualizer("/tmp/verify_glue_viz", "test_scene")
    vis.set_map(sim, map_res=768)
    coord = 0 if vis.fow_mask.shape[0] < vis.fow_mask.shape[1] else 1
    top_down, semantic = draw_map(sim, st.position[1], 0.05, use_sim=True, map_res=vis.fow_mask.shape[coord])
    assert semantic.shape == vis.fow_mask.shape, f"draw_map shape {semantic.shape} != fow_mask {vis.fow_mask.shape}"
    assert top_down.ndim == 3 and top_down.shape[2] == 3
    print(f"  draw_map(use_sim=True): shape={semantic.shape} matches fow_mask OK")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=str, default=None, help="Optional .glb scene path for Habitat-Sim oracle test")
    args = parser.parse_args()

    check_imports()
    check_algebra()
    if args.scene:
        check_habitat_oracle(args.scene)
    else:
        print("[3/3] Skipped Habitat-Sim oracle (pass --scene /path/to/scene.glb to run).")
    print("ALL CHECKS PASSED.")
