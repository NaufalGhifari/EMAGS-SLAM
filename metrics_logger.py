"""Unified observational metrics & runtime breakdown logger for EMAGS-SLAM.

Records exploration/reconstruction metrics, GPU FIM evaluation counts, VLM API
counters, and per-module wall-clock timings with zero algorithmic side effects.
Exports:
  - <run_dir>/metrics_summary.json   (full structured record)
  - <run_dir>/metrics_summary.csv    (flat single-row summary)
  - <workdir>/benchmark_summary.csv  (append/upsert master table across runs)
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import subprocess
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional


CSV_COLUMNS: List[str] = [
    "timestamp_utc",
    "run_name",
    "scene_id",
    "dataset_type",
    "slam_config",
    "policy_name",
    "frontier_select_method",
    "sparse_fim_mode",
    "revisit_gate_mode",
    "local_planner_mode",
    "sensor_4dof_enabled",
    "num_frames_target",
    "frames_executed",
    "num_keyframes",
    "num_gaussians_final",
    "img_resolution",
    "gpu_name",
    "git_commit",
    # Reconstruction & exploration quality
    "completeness_pct",
    "coverage_m2",
    "ate_rmse_m",
    "ate_mean_m",
    "ate_median_m",
    "ate_max_m",
    "psnr_db",
    "ssim",
    "lpips",
    "depth_mae_m",
    "num_eval_views",
    "path_length_m",
    # Compute & GPU FIM counters
    "planning_cycles",
    "total_paths_evaluated",
    "gpu_fim_evals_path",
    "gpu_fim_evals_exploration_total",
    "gpu_fim_evals_per_step",
    "gpu_fim_evals_total_per_step",
    "gpu_fim_evals_per_plan_cycle",
    "vlm_api_calls",
    "vlm_api_failures",
    "stuck_events",
    # Runtime breakdown (seconds)
    "tracking_s",
    "occ_map_update_s",
    "global_planning_s",
    "vlm_api_s",
    "h_train_s",
    "local_planning_s",
    "path_fim_eval_s",
    "sleep_idle_s",
    "exploration_active_s",
    "exploration_wall_s",
    "color_refinement_s",
    "final_eval_s",
    "total_wall_s",
]


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _get_gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "cpu"


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, 6)
    except Exception:
        return None


def _cfg_get(cfg: Any, path: str, default: Any = None) -> Any:
    cur = cfg
    for part in path.split("."):
        try:
            cur = cur[part]
        except Exception:
            try:
                cur = getattr(cur, part)
            except Exception:
                return default
    return cur


class RunMetricsLogger:
    """Purely observational timer & metrics aggregator for a single SLAM run."""

    def __init__(self, slam_config: Any, options: Any, scene_id: str, run_dir: str):
        self.slam_config = slam_config
        self.options = options
        self.scene_id = scene_id
        self.run_dir = run_dir
        self.workdir = str(slam_config["workdir"])

        self.start_wall = time.perf_counter()
        self.timings_s: Dict[str, float] = {
            "tracking_s": 0.0,
            "occ_map_update_s": 0.0,
            "global_planning_s": 0.0,
            "vlm_api_s": 0.0,
            "h_train_s": 0.0,
            "local_planning_s": 0.0,
            "path_fim_eval_s": 0.0,
            "sleep_idle_s": 0.0,
            "exploration_wall_s": 0.0,
            "color_refinement_s": 0.0,
            "final_eval_s": 0.0,
        }
        self.call_counts: Dict[str, int] = {k: 0 for k in self.timings_s}
        self.counters: Dict[str, int] = {
            "planning_cycles": 0,
            "total_paths_evaluated": 0,
            "gpu_fim_evals_path": 0,
            "gpu_fim_evals_exploration_total": 0,
            "vlm_api_calls": 0,
            "vlm_api_failures": 0,
            "stuck_events": 0,
        }

    @contextmanager
    def timer(self, key: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.timings_s[key] = self.timings_s.get(key, 0.0) + dt
            self.call_counts[key] = self.call_counts.get(key, 0) + 1

    def add_time(self, key: str, seconds: float, calls: int = 1):
        self.timings_s[key] = self.timings_s.get(key, 0.0) + float(seconds)
        self.call_counts[key] = self.call_counts.get(key, 0) + int(calls)

    def inc(self, key: str, amount: int = 1):
        self.counters[key] = self.counters.get(key, 0) + int(amount)

    def set_counter(self, key: str, value: int):
        self.counters[key] = int(value)

    def _load_ate_stats(self) -> Dict[str, Optional[float]]:
        stats_path = os.path.join(self.run_dir, "plot", "stats_final.json")
        if not os.path.exists(stats_path):
            return {}
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                "ate_rmse_m": _safe_float(data.get("rmse")),
                "ate_mean_m": _safe_float(data.get("mean")),
                "ate_median_m": _safe_float(data.get("median")),
                "ate_max_m": _safe_float(data.get("max")),
                "ate_std_m": _safe_float(data.get("std")),
            }
        except Exception:
            return {}

    def build_summary(
        self,
        *,
        frames_executed: int,
        path_length_m: float,
        eval_metrics: Optional[Dict[str, Any]] = None,
        num_keyframes: int = 0,
        num_gaussians_final: int = 0,
        vlm_api_calls: int = 0,
        vlm_api_failures: int = 0,
        vlm_api_time_s: float = 0.0,
    ) -> Dict[str, Any]:
        eval_metrics = eval_metrics or {}
        total_wall_s = time.perf_counter() - self.start_wall

        # Sync VLM stats from planner if provided
        if vlm_api_calls > 0 or vlm_api_time_s > 0.0:
            self.counters["vlm_api_calls"] = int(vlm_api_calls)
            self.counters["vlm_api_failures"] = int(vlm_api_failures)
            self.timings_s["vlm_api_s"] = float(vlm_api_time_s)
            self.call_counts["vlm_api_s"] = int(vlm_api_calls)

        exploration_wall_s = self.timings_s.get("exploration_wall_s", 0.0)
        sleep_idle_s = self.timings_s.get("sleep_idle_s", 0.0)
        exploration_active_s = max(0.0, exploration_wall_s - sleep_idle_s)

        ate_stats = self._load_ate_stats()

        denom_frames = max(1, int(frames_executed))
        denom_cycles = max(1, int(self.counters.get("planning_cycles", 0)))
        gpu_fim_path = int(self.counters.get("gpu_fim_evals_path", 0))
        gpu_fim_exp_total = int(self.counters.get("gpu_fim_evals_exploration_total", 0))

        # Per-module runtime breakdown with percentages of active exploration time
        runtime_breakdown: Dict[str, Dict[str, Any]] = {}
        active_denom = exploration_active_s if exploration_active_s > 1e-9 else 1.0
        for key, sec in self.timings_s.items():
            cnt = self.call_counts.get(key, 0)
            entry = {
                "total_s": round(sec, 4),
                "calls": cnt,
                "mean_ms": round((sec / cnt) * 1000.0, 2) if cnt > 0 else 0.0,
            }
            if key not in ("sleep_idle_s", "exploration_wall_s", "color_refinement_s", "final_eval_s"):
                entry["pct_of_active_exploration"] = round((sec / active_denom) * 100.0, 2)
            runtime_breakdown[key] = entry

        runtime_breakdown["exploration_active_s"] = {"total_s": round(exploration_active_s, 4)}
        runtime_breakdown["total_wall_s"] = {"total_s": round(total_wall_s, 4)}

        summary: Dict[str, Any] = {
            "metadata": {
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "run_name": str(self.slam_config["run_name"]),
                "scene_id": str(self.scene_id),
                "dataset_type": str(getattr(self.options, "dataset_type", "")),
                "slam_config": str(getattr(self.options, "slam_config", "")),
                "policy_name": str(_cfg_get(self.slam_config, "policy.name", "")),
                "frontier_select_method": str(_cfg_get(self.slam_config, "explore.frontier_select_method", "")),
                "sparse_fim_mode": str(_cfg_get(self.slam_config, "sparse_fim.mode", "dense")),
                "revisit_gate_mode": str(_cfg_get(self.slam_config, "revisit_gate.mode", "none")),
                "local_planner_mode": str(_cfg_get(self.slam_config, "local_planner.mode", "astar")),
                "sensor_4dof_enabled": bool(_cfg_get(self.slam_config, "sensor_4dof.enabled", False)),
                "num_frames_target": int(self.slam_config["num_frames"]),
                "frames_executed": int(frames_executed),
                "num_keyframes": int(num_keyframes),
                "num_gaussians_final": int(num_gaussians_final),
                "img_width": int(self.slam_config["img_width"]),
                "img_height": int(self.slam_config["img_height"]),
                "forward_step_size": float(self.slam_config["forward_step_size"]),
                "turn_angle": float(self.slam_config["turn_angle"]),
                "height_lower": float(_cfg_get(self.slam_config, "policy.height_lower", 0.1)),
                "height_upper": float(_cfg_get(self.slam_config, "policy.height_upper", 1.3)),
                "gpu_name": _get_gpu_name(),
                "git_commit": _get_git_commit(),
            },
            "quality": {
                "completeness_pct": _safe_float(eval_metrics.get("coverage(%)")),
                "coverage_m2": _safe_float(eval_metrics.get("coverage(m^2)")),
                "ate_rmse_m": ate_stats.get("ate_rmse_m"),
                "ate_mean_m": ate_stats.get("ate_mean_m"),
                "ate_median_m": ate_stats.get("ate_median_m"),
                "ate_max_m": ate_stats.get("ate_max_m"),
                "ate_std_m": ate_stats.get("ate_std_m"),
                "psnr_db": _safe_float(eval_metrics.get("psnr")),
                "ssim": _safe_float(eval_metrics.get("ssim")),
                "lpips": _safe_float(eval_metrics.get("lpips")),
                "depth_mae_m": _safe_float(eval_metrics.get("depth_mae")),
                "num_eval_views": int(eval_metrics.get("num_eval_views", 0)),
                "path_length_m": _safe_float(path_length_m),
            },
            "compute": {
                "planning_cycles": int(self.counters.get("planning_cycles", 0)),
                "total_paths_evaluated": int(self.counters.get("total_paths_evaluated", 0)),
                "gpu_fim_evals_path": gpu_fim_path,
                "gpu_fim_evals_exploration_total": gpu_fim_exp_total,
                "gpu_fim_evals_per_step": round(gpu_fim_path / denom_frames, 4),
                "gpu_fim_evals_total_per_step": round(gpu_fim_exp_total / denom_frames, 4),
                "gpu_fim_evals_per_plan_cycle": (
                    round(gpu_fim_path / denom_cycles, 2)
                    if self.counters.get("planning_cycles", 0) > 0
                    else 0.0
                ),
                "vlm_api_calls": int(self.counters.get("vlm_api_calls", 0)),
                "vlm_api_failures": int(self.counters.get("vlm_api_failures", 0)),
                "stuck_events": int(self.counters.get("stuck_events", 0)),
            },
            "runtime_breakdown": runtime_breakdown,
        }
        return summary

    @staticmethod
    def _flatten_row(summary: Dict[str, Any]) -> Dict[str, Any]:
        m = summary["metadata"]
        q = summary["quality"]
        c = summary["compute"]
        r = summary["runtime_breakdown"]
        return {
            "timestamp_utc": m["timestamp_utc"],
            "run_name": m["run_name"],
            "scene_id": m["scene_id"],
            "dataset_type": m["dataset_type"],
            "slam_config": m["slam_config"],
            "policy_name": m["policy_name"],
            "frontier_select_method": m["frontier_select_method"],
            "sparse_fim_mode": m["sparse_fim_mode"],
            "revisit_gate_mode": m["revisit_gate_mode"],
            "local_planner_mode": m["local_planner_mode"],
            "sensor_4dof_enabled": m["sensor_4dof_enabled"],
            "num_frames_target": m["num_frames_target"],
            "frames_executed": m["frames_executed"],
            "num_keyframes": m["num_keyframes"],
            "num_gaussians_final": m["num_gaussians_final"],
            "img_resolution": f"{m['img_width']}x{m['img_height']}",
            "gpu_name": m["gpu_name"],
            "git_commit": m["git_commit"],
            "completeness_pct": q["completeness_pct"],
            "coverage_m2": q["coverage_m2"],
            "ate_rmse_m": q["ate_rmse_m"],
            "ate_mean_m": q["ate_mean_m"],
            "ate_median_m": q["ate_median_m"],
            "ate_max_m": q["ate_max_m"],
            "psnr_db": q["psnr_db"],
            "ssim": q["ssim"],
            "lpips": q["lpips"],
            "depth_mae_m": q["depth_mae_m"],
            "num_eval_views": q["num_eval_views"],
            "path_length_m": q["path_length_m"],
            "planning_cycles": c["planning_cycles"],
            "total_paths_evaluated": c["total_paths_evaluated"],
            "gpu_fim_evals_path": c["gpu_fim_evals_path"],
            "gpu_fim_evals_exploration_total": c["gpu_fim_evals_exploration_total"],
            "gpu_fim_evals_per_step": c["gpu_fim_evals_per_step"],
            "gpu_fim_evals_total_per_step": c["gpu_fim_evals_total_per_step"],
            "gpu_fim_evals_per_plan_cycle": c["gpu_fim_evals_per_plan_cycle"],
            "vlm_api_calls": c["vlm_api_calls"],
            "vlm_api_failures": c["vlm_api_failures"],
            "stuck_events": c["stuck_events"],
            "tracking_s": r["tracking_s"]["total_s"],
            "occ_map_update_s": r["occ_map_update_s"]["total_s"],
            "global_planning_s": r["global_planning_s"]["total_s"],
            "vlm_api_s": r["vlm_api_s"]["total_s"],
            "h_train_s": r["h_train_s"]["total_s"],
            "local_planning_s": r["local_planning_s"]["total_s"],
            "path_fim_eval_s": r["path_fim_eval_s"]["total_s"],
            "sleep_idle_s": r["sleep_idle_s"]["total_s"],
            "exploration_active_s": r["exploration_active_s"]["total_s"],
            "exploration_wall_s": r["exploration_wall_s"]["total_s"],
            "color_refinement_s": r["color_refinement_s"]["total_s"],
            "final_eval_s": r["final_eval_s"]["total_s"],
            "total_wall_s": r["total_wall_s"]["total_s"],
        }

    def finalize_and_save(self, **kwargs) -> Dict[str, Any]:
        summary = self.build_summary(**kwargs)
        os.makedirs(self.run_dir, exist_ok=True)

        # 1. Per-run JSON
        json_path = os.path.join(self.run_dir, "metrics_summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # 2. Per-run flat CSV
        row = self._flatten_row(summary)
        csv_path = os.path.join(self.run_dir, "metrics_summary.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerow(row)

        # 3. Master workdir benchmark table (append/upsert by run_name)
        master_csv = os.path.join(self.workdir, "benchmark_summary.csv")
        existing_rows: List[Dict[str, Any]] = []
        if os.path.exists(master_csv):
            try:
                with open(master_csv, "r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for r_old in reader:
                        if r_old.get("run_name") != row["run_name"]:
                            existing_rows.append(r_old)
            except Exception:
                existing_rows = []
        existing_rows.append(row)
        os.makedirs(self.workdir, exist_ok=True)
        with open(master_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for r_out in existing_rows:
                writer.writerow(r_out)

        return summary

    @staticmethod
    def format_console_summary(summary: Dict[str, Any], run_dir: str, workdir: str) -> str:
        m = summary["metadata"]
        q = summary["quality"]
        c = summary["compute"]
        r = summary["runtime_breakdown"]

        def fmt(val: Optional[float], spec: str = ".4f", suffix: str = "") -> str:
            return "N/A" if val is None else f"{val:{spec}}{suffix}"

        lines = [
            "",
            "=" * 72,
            f"  EMAGS-SLAM Benchmark Summary — {m['run_name']}",
            "=" * 72,
            f"  Frames / KFs / GS  : {m['frames_executed']}/{m['num_frames_target']} frames | {m['num_keyframes']} KFs | {m['num_gaussians_final']:,} Gaussians",
            f"  Completeness       : {fmt(q['completeness_pct'], '.2f', '%')} ({fmt(q['coverage_m2'], '.2f', ' m^2')}) | Path Length: {fmt(q['path_length_m'], '.2f', ' m')}",
            f"  ATE RMSE (max)     : {fmt(q['ate_rmse_m'], '.5f', ' m')} (max {fmt(q['ate_max_m'], '.5f', ' m')})",
            f"  Rendering          : PSNR={fmt(q['psnr_db'], '.2f', ' dB')} | SSIM={fmt(q['ssim'], '.4f')} | LPIPS={fmt(q['lpips'], '.4f')} | Depth MAE={fmt(q['depth_mae_m'], '.4f', ' m')}",
            f"  GPU FIM Evals      : path={c['gpu_fim_evals_path']} ({c['gpu_fim_evals_per_step']:.2f}/step, {c['gpu_fim_evals_per_plan_cycle']:.1f}/plan) | total_exp={c['gpu_fim_evals_exploration_total']} ({c['gpu_fim_evals_total_per_step']:.2f}/step)",
            f"  VLM / Planning     : plan_cycles={c['planning_cycles']} | paths_eval={c['total_paths_evaluated']} | vlm_calls={c['vlm_api_calls']} (fail={c['vlm_api_failures']}) | stuck={c['stuck_events']}",
            "  Runtime Breakdown  :",
            f"    Tracking         : {r['tracking_s']['total_s']:7.2f}s ({r['tracking_s'].get('pct_of_active_exploration', 0):5.1f}% active)",
            f"    Occ Map Update   : {r['occ_map_update_s']['total_s']:7.2f}s ({r['occ_map_update_s'].get('pct_of_active_exploration', 0):5.1f}% active)",
            f"    Global Planning  : {r['global_planning_s']['total_s']:7.2f}s ({r['global_planning_s'].get('pct_of_active_exploration', 0):5.1f}% active) [VLM API: {r['vlm_api_s']['total_s']:.2f}s]",
            f"    H_train Build    : {r['h_train_s']['total_s']:7.2f}s ({r['h_train_s'].get('pct_of_active_exploration', 0):5.1f}% active)",
            f"    Local Planning   : {r['local_planning_s']['total_s']:7.2f}s ({r['local_planning_s'].get('pct_of_active_exploration', 0):5.1f}% active)",
            f"    Path FIM Eval    : {r['path_fim_eval_s']['total_s']:7.2f}s ({r['path_fim_eval_s'].get('pct_of_active_exploration', 0):5.1f}% active)",
            f"    Explore Active   : {r['exploration_active_s']['total_s']:7.2f}s | Idle sleep: {r['sleep_idle_s']['total_s']:.2f}s | Wall: {r['exploration_wall_s']['total_s']:.2f}s",
            f"    Refine / Eval    : refine={r['color_refinement_s']['total_s']:.2f}s | eval={r['final_eval_s']['total_s']:.2f}s | Total Wall: {r['total_wall_s']['total_s']:.2f}s",
            f"  Saved To           : {os.path.join(run_dir, 'metrics_summary.json')}",
            f"  Master Table       : {os.path.join(workdir, 'benchmark_summary.csv')}",
            "=" * 72,
        ]
        return "\n".join(lines)
