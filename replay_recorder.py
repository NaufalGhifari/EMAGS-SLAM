"""Opt-in interactive 3D replay recorder using Rerun (.rrd).

Records the evolving 3DGS map, moving camera frustum, live RGB-D views,
estimated vs. ground-truth trajectories, 5 cm 2D occupancy map, planned
paths, frontiers, and scalar telemetry into <run_dir>/replay.rrd so any
local or Google Colab run can be interactively rewatched in 3D afterwards
with `rerun replay.rrd` or https://app.rerun.io.

Zero overhead when enabled=False (never imports rerun). Gracefully degrades
to a no-op with a warning if rerun-sdk is not installed.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import numpy as np

logger = logging.getLogger("rich")

SH_C0 = 0.28209479177387814


class RerunReplayRecorder:
    """Lightweight interactive 3D timeline recorder backed by rerun-sdk."""

    def __init__(
        self,
        enabled: bool,
        run_dir: str,
        run_name: str,
        map_every: int = 10,
        max_points: int = 150000,
        img_vis_size: int = 320,
    ):
        self.enabled = False
        self.rr = None
        self.rrd_path = os.path.join(run_dir, "replay.rrd")
        self.map_every = max(1, int(map_every))
        self.max_points = max(1000, int(max_points))
        self.img_vis_size = max(64, int(img_vis_size))

        self._est_traj: List[np.ndarray] = []
        self._gt_traj: List[np.ndarray] = []
        self._pinhole_logged = False

        if not enabled:
            return

        try:
            import rerun as rr
        except ImportError:
            logger.warning(
                "Requested --record_replay, but 'rerun-sdk' is not installed "
                "(install via `pip install rerun-sdk`). Continuing without 3D replay."
            )
            return

        os.makedirs(run_dir, exist_ok=True)
        self.rr = rr
        self.enabled = True

        rr.init(run_name, spawn=False)
        rr.save(self.rrd_path)

        # Habitat & MonoGS world frame is right-handed with +Y up (RUB)
        try:
            rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)
        except Exception:
            pass

        logger.info(
            f"Recording interactive 3D replay to {self.rrd_path} "
            f"(map_every={self.map_every}, max_points={self.max_points})"
        )

    def _set_step(self, step: int) -> None:
        rr = self.rr
        if hasattr(rr, "set_time"):
            try:
                rr.set_time("step", sequence=int(step))
                return
            except TypeError:
                pass
        rr.set_time_sequence("step", int(step))

    def _log_scalar(self, entity_path: str, value: float) -> None:
        rr = self.rr
        if hasattr(rr, "Scalars"):
            rr.log(entity_path, rr.Scalars(float(value)))
        elif hasattr(rr, "Scalar"):
            rr.log(entity_path, rr.Scalar(float(value)))

    def _log_rgb_image(self, entity_path: str, rgb_u8: np.ndarray, jpeg_quality: int = 80) -> None:
        rr = self.rr
        img_arch = rr.Image(rgb_u8)
        if hasattr(img_arch, "compress"):
            try:
                img_arch = img_arch.compress(jpeg_quality=jpeg_quality)
            except Exception:
                pass
        rr.log(entity_path, img_arch)

    def _log_gaussians(self, gaussians, force: bool = False, step: int = 0) -> int:
        if gaussians is None:
            return 0
        xyz_t = gaussians.get_xyz
        if xyz_t is None or xyz_t.shape[0] == 0:
            return 0

        num_total = int(xyz_t.shape[0])
        if not force and (step % self.map_every != 0):
            return num_total

        try:
            opacity = gaussians.get_opacity.detach().squeeze(-1)
            mask = opacity > 0.05
            if int(mask.sum().item()) == 0:
                mask = opacity >= 0.0

            xyz = xyz_t.detach()[mask]
            feat_dc = gaussians._features_dc.detach()[mask, 0, :]
            scales = gaussians.get_scaling.detach()[mask].mean(dim=-1)

            n_vis = int(xyz.shape[0])
            if n_vis > self.max_points:
                stride = max(1, n_vis // self.max_points)
                xyz = xyz[::stride][: self.max_points]
                feat_dc = feat_dc[::stride][: self.max_points]
                scales = scales[::stride][: self.max_points]

            rgb = (feat_dc * SH_C0 + 0.5).clamp(0.0, 1.0)
            rgb_u8 = (rgb * 255.0).byte().cpu().numpy()
            xyz_np = xyz.float().cpu().numpy()
            radii_np = scales.clamp(0.005, 0.035).float().cpu().numpy()

            self.rr.log(
                "world/map/gaussians",
                self.rr.Points3D(xyz_np, colors=rgb_u8, radii=radii_np),
            )
        except Exception as e:
            logger.debug(f"Rerun gaussian snapshot skipped at step {step}: {e}")

        return num_total

    def log_step(
        self,
        step: int,
        *,
        c2w_est: np.ndarray,
        c2w_gt: Optional[np.ndarray] = None,
        rgb=None,
        depth=None,
        K: Optional[np.ndarray] = None,
        gaussians=None,
        occ_map=None,
        cam_pos_map: Optional[np.ndarray] = None,
        pose_H=None,
        ate_rmse: Optional[float] = None,
        path_length_m: Optional[float] = None,
    ) -> None:
        if not self.enabled:
            return

        rr = self.rr
        self._set_step(step)

        try:
            c2w_est = np.asarray(c2w_est, dtype=np.float32)
            # OpenCV camera-to-world (RDF camera -> RUB world)
            rr.log(
                "world/camera",
                rr.Transform3D(
                    translation=c2w_est[:3, 3],
                    mat3x3=c2w_est[:3, :3],
                ),
            )

            # Log RGB & Depth downscaled for compact .rrd files
            if rgb is not None:
                import cv2
                rgb_np = rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb)
                if rgb_np.dtype != np.uint8:
                    rgb_np = np.clip(rgb_np * (255.0 if rgb_np.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
                h_orig, w_orig = rgb_np.shape[:2]
                scale = min(1.0, self.img_vis_size / float(max(h_orig, w_orig)))
                w_vis = max(1, int(round(w_orig * scale)))
                h_vis = max(1, int(round(h_orig * scale)))

                if not self._pinhole_logged and K is not None:
                    K_np = K.detach().cpu().numpy() if hasattr(K, "detach") else np.asarray(K)
                    K_3x3 = K_np[:3, :3].astype(np.float32).copy()
                    K_3x3[0, 0] *= w_vis / float(w_orig)
                    K_3x3[0, 2] *= w_vis / float(w_orig)
                    K_3x3[1, 1] *= h_vis / float(h_orig)
                    K_3x3[1, 2] *= h_vis / float(h_orig)
                    rr.log(
                        "world/camera",
                        rr.Pinhole(
                            image_from_camera=K_3x3,
                            width=w_vis,
                            height=h_vis,
                            camera_xyz=rr.ViewCoordinates.RDF,
                            image_plane_distance=0.35,
                        ),
                        static=True,
                    )
                    self._pinhole_logged = True

                rgb_vis = cv2.resize(rgb_np, (w_vis, h_vis), interpolation=cv2.INTER_AREA)
                self._log_rgb_image("world/camera/rgb", rgb_vis, jpeg_quality=80)

                if depth is not None:
                    d_np = depth.detach().cpu().numpy() if hasattr(depth, "detach") else np.asarray(depth)
                    d_np = np.squeeze(d_np).astype(np.float32)
                    d_vis = cv2.resize(d_np, (w_vis, h_vis), interpolation=cv2.INTER_NEAREST)
                    rr.log("world/camera/depth", rr.DepthImage(d_vis, meter=1.0))

            # Trajectories (estimated + GT)
            self._est_traj.append(c2w_est[:3, 3].copy())
            if len(self._est_traj) >= 2:
                rr.log(
                    "world/trajectory/est",
                    rr.LineStrips3D([np.stack(self._est_traj, axis=0)], colors=[[40, 220, 90]], radii=0.015),
                )
            if c2w_gt is not None:
                c2w_gt = np.asarray(c2w_gt, dtype=np.float32)
                self._gt_traj.append(c2w_gt[:3, 3].copy())
                if len(self._gt_traj) >= 2:
                    rr.log(
                        "world/trajectory/gt",
                        rr.LineStrips3D([np.stack(self._gt_traj, axis=0)], colors=[[180, 180, 180]], radii=0.01),
                    )

            # Growing 3DGS map snapshot
            num_gs = self._log_gaussians(gaussians, force=(step == 0), step=step)
            if num_gs > 0:
                self._log_scalar("metrics/num_gaussians", float(num_gs))

            # 2D occupancy map (every 2 steps to keep file compact)
            if occ_map is not None and (step % 2 == 0):
                import cv2
                occ_cls = occ_map.argmax(0).detach().cpu().numpy() if hasattr(occ_map, "detach") else np.argmax(occ_map, axis=0)
                vis = np.full((occ_cls.shape[0], occ_cls.shape[1], 3), 30, dtype=np.uint8)
                vis[occ_cls == 2] = [215, 215, 215]  # free
                vis[occ_cls == 1] = [220, 60, 60]    # occupied
                if cam_pos_map is not None:
                    cx, cz = int(cam_pos_map[0]), int(cam_pos_map[1])
                    if 0 <= cz < vis.shape[0] and 0 <= cx < vis.shape[1]:
                        cv2.circle(vis, (cx, cz), 5, (40, 130, 255), -1)
                vis_small = cv2.resize(vis, (384, 384), interpolation=cv2.INTER_NEAREST)
                self._log_rgb_image("maps/occupancy", vis_small, jpeg_quality=85)

            # Live scalar telemetry
            if pose_H is not None:
                try:
                    import torch
                    det_val = torch.linalg.det(pose_H)
                    if det_val.item() > 0:
                        self._log_scalar("metrics/log_det_pose_H", float(torch.log(det_val).item()))
                except Exception:
                    pass
            if ate_rmse is not None:
                self._log_scalar("metrics/ate_rmse_m", float(ate_rmse))
            if path_length_m is not None:
                self._log_scalar("metrics/path_length_m", float(path_length_m))

        except Exception as e:
            logger.debug(f"Rerun step logging failed at step {step}: {e}")

    def log_plan(
        self,
        step: int,
        *,
        best_goal: Optional[np.ndarray] = None,
        best_world_path: Optional[List[np.ndarray]] = None,
        cam_height: float = 0.0,
        global_points: Optional[np.ndarray] = None,
    ) -> None:
        if not self.enabled:
            return

        rr = self.rr
        self._set_step(step)
        try:
            if best_world_path is not None and len(best_world_path) >= 2:
                pts = np.array(
                    [[float(p[0]), float(cam_height), float(p[1])] for p in best_world_path],
                    dtype=np.float32,
                )
                rr.log(
                    "world/planning/selected_path",
                    rr.LineStrips3D([pts], colors=[[255, 220, 40]], radii=0.02),
                )

            if best_goal is not None:
                goal_np = np.asarray(best_goal, dtype=np.float32)
                goal_pos = goal_np[:3, 3] if goal_np.ndim == 2 else goal_np[:3]
                rr.log(
                    "world/planning/goal",
                    rr.Points3D(goal_pos[None, :], colors=[[255, 40, 220]], radii=0.09),
                )

            if global_points is not None and len(global_points) > 0:
                gp = np.asarray(global_points, dtype=np.float32)
                cand_pos = gp[:, :3, 3] if gp.ndim == 3 else gp[:, :3]
                rr.log(
                    "world/planning/candidates",
                    rr.Points3D(cand_pos, colors=[[255, 140, 30]], radii=0.045),
                )
        except Exception as e:
            logger.debug(f"Rerun plan logging failed at step {step}: {e}")

    def log_final_map(self, step: int, gaussians) -> None:
        if not self.enabled:
            return
        self._set_step(step)
        self._log_gaussians(gaussians, force=True, step=step)

    def close(self) -> None:
        if not self.enabled:
            return
        try:
            self.rr.disconnect()
        except Exception:
            pass
        logger.info(
            f"Saved interactive 3D replay to {self.rrd_path} "
            f"(open with `rerun {self.rrd_path}` or https://app.rerun.io)"
        )
