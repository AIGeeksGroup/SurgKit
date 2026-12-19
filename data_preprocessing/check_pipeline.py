#!/usr/bin/env python
"""End-to-end self-check for build_lerobot_v2.py + sonogym_{guidance,surgery}_config.py."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def _make_raw(raw_dir: Path, task: str, us_mode: str = "conv", n_eps: int = 3, T: int = 24, fps: int = 30):
    raw_dir.mkdir(parents=True, exist_ok=True)
    us_gain = 4.0 if task == "surgery" else 1.0
    (raw_dir / "rollout_meta.json").write_text(json.dumps({"task": task, "us_mode": us_mode, "us_gain": us_gain, "fps": fps}))
    rng = np.random.default_rng(0)
    for ep in range(n_eps):
        w, h = 160, 120
        for suffix in ("tpv", "wrist"):
            vw = cv2.VideoWriter(str(raw_dir / f"ep_{ep:06d}_{suffix}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
            assert vw.isOpened()
            for _ in range(T):
                vw.write(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
            vw.release()

        bad = ep == n_eps - 1
        if task == "guidance":
            us = rng.integers(0, 200, (T, 200, 150), dtype=np.uint8)
            act = rng.normal(0, 0.1, (T, 3)).astype(np.float32)
            obs_state = np.zeros((T, 2), dtype=np.float32)
            metrics = {"pos_err_mm": 25.0 if bad else 0.4, "rot_err_deg": 8.5, "patient": "s0010"}
            gt = {
                "gt_seg_mask": rng.integers(0, 5, (T, 200, 150), dtype=np.uint8),
                "gt_cur_cmd_pose": rng.normal(0, 1, (T, 3)).astype(np.float32),
                "gt_goal_cmd_pose": rng.normal(0, 1, (T, 3)).astype(np.float32),
                "gt_human_to_ee": rng.normal(0, 1, (T, 7)).astype(np.float32),
            }
        else:
            us = rng.integers(0, 60, (T, 5, 50, 37, 3), dtype=np.uint8)
            act = rng.normal(0, 0.01, (T, 6)).astype(np.float32)
            obs_state = rng.normal(0, 0.1, (T, 7)).astype(np.float32)
            metrics = {
                "side_err_mm": 9.0 if bad else 0.1,
                "insert_err_mm": 0.2,
                "rot_err_deg": 1.0,
                "safe_ratio": 0.96,
                "patient": "s0010",
            }
            gt = {
                "gt_seg_mask": rng.integers(0, 5, (T, 5, 50, 37), dtype=np.uint8),
                "gt_traj_state": rng.normal(0, 0.05, (T, 3)).astype(np.float32),
                "gt_is_safe": np.ones(T, dtype=np.uint8),
                "gt_human_to_tip": rng.normal(0, 1, (T, 7)).astype(np.float32),
                "gt_traj_geom": rng.normal(0, 1, (8,)).astype(np.float32),
            }
        eef = np.zeros((T, 7), dtype=np.float32)
        eef[:, :3] = np.linspace(0.0, 0.1, T)[:, None] + rng.normal(0, 0.002, (T, 3))
        eef[:, 6] = 1.0
        np.savez_compressed(
            raw_dir / f"ep_{ep:06d}.npz",
            us=us,
            action=act,
            obs_state=obs_state,
            joint_pos=rng.normal(0, 0.5, (T, 7)).astype(np.float32),
            eef_pose=eef,
            metrics=json.dumps(metrics),
            **gt,
        )


def _verify_loader(out_dir: Path, task: str):
    code = f"""
import json, sys, numpy as np
sys.path.insert(0, {str(ROOT)!r})
import sonogym_{task}_config
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.types import EmbodimentTag
tag = EmbodimentTag.NEW_EMBODIMENT
loader = LeRobotEpisodeLoader(dataset_path={str(out_dir)!r}, modality_configs=MODALITY_CONFIGS[tag.value], video_backend="torchcodec")
ep0 = loader[0]
assert "video.tpv_camera" in ep0.columns and "video.wrist_camera" in ep0.columns and "video.ultrasound" in ep0.columns
assert "state.joint_angles" in ep0.columns and "action.eef_pose" in ep0.columns and "language.task" in ep0.columns
if {task!r} == "surgery":
    assert "state.task_state" in ep0.columns
else:
    assert "state.task_state" not in ep0.columns
assert len(ep0) == 24
print(f"[check] {task}: OK (cols={{list(ep0.columns)}})")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def main():
    with tempfile.TemporaryDirectory(prefix="sonogym_check_") as tmp:
        tmp_path = Path(tmp)
        for task in ("guidance", "surgery"):
            raw_dir = tmp_path / f"raw_{task}"
            out_dir = tmp_path / f"lerobot_{task}"
            _make_raw(raw_dir, task)
            subprocess.run(
                [sys.executable, str(ROOT / "build_lerobot_v2.py"), "--raw_dir", str(raw_dir), "--out_dir", str(out_dir), "--workers", "2"],
                check=True,
            )
            for req in ("info.json", "modality.json", "episodes.jsonl", "tasks.jsonl", "stats.json", "relative_stats.json", "temporal_stats.json"):
                assert (out_dir / "meta" / req).is_file(), f"Missing meta/{req} for {task}"
            info = json.loads((out_dir / "meta/info.json").read_text())
            assert info["total_episodes"] == 2
            assert info["total_videos"] == 6
            assert info["sonogym_us_gain"] == (4.0 if task == "surgery" else 1.0)
            assert "gt_seg_mask" in info["sonogym_gt_keys"]
            gt0 = np.load(out_dir / "gt/chunk-000/episode_000000.npz")
            assert len(gt0["gt_seg_mask"]) == 24
            tstats = json.loads((out_dir / "meta/temporal_stats.json").read_text())
            assert np.asarray(tstats["action"]["eef_pose"]["mean"]).shape == (16, 3)
            if task == "surgery":
                assert "task_state" in tstats["state"], "Missing task_state stats for surgery"
            _verify_loader(out_dir, task)


if __name__ == "__main__":
    main()
