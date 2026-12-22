#!/usr/bin/env python
"""Convert AutoDL raw SonoGym rollouts -> GR00T-H LeRobot v2.1 dataset on hai.

Runs entirely on hai (CPU/H100):
  1) Filters episodes by terminal quality metrics
  2) Encodes tpv_camera & ultrasound into H.264 yuv420p MP4s (parallel across CPUs)
  3) Writes LeRobot v2.1 parquet files + meta/{info,modality}.json + {episodes,tasks}.jsonl
  4) Computes GR00T-H meta/{stats,relative_stats,temporal_stats}.json
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import av
import cv2
import numpy as np
import pandas as pd

TASK_TEXT = {
    "guidance": "Navigate the ultrasound probe to the transverse L4 lumbar vertebra plane.",
    "surgery": "Guide the surgical drill safely along the L4 pedicle trajectory to the target.",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunks_size", type=int, default=1000)
    ap.add_argument("--max_pos_err_mm", type=float, default=5.0, help="Task 1 filter")
    ap.add_argument("--max_side_err_mm", type=float, default=2.0, help="Task 3 filter")
    ap.add_argument("--max_insert_err_mm", type=float, default=2.0, help="Task 3 filter")
    ap.add_argument("--min_safe_ratio", type=float, default=0.90, help="Task 3 filter")
    ap.add_argument("--max_per_patient", type=int, default=0, help="0 -> keep all passing; >0 -> cap per patient")
    ap.add_argument("--us_gain", type=float, default=1.0, help="Optional extra US brightness multiplier after rollout")
    ap.add_argument("--skip_stats", action="store_true")
    return ap.parse_args()


def _passes_filter(task, m, args):
    if task == "guidance":
        return m["pos_err_mm"] <= args.max_pos_err_mm
    return (
        m["side_err_mm"] <= args.max_side_err_mm
        and m["insert_err_mm"] <= args.max_insert_err_mm
        and m["safe_ratio"] >= args.min_safe_ratio
    )


def _encode_h264(path: Path, frames_rgb: np.ndarray, fps: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    t, h, w, c = frames_rgb.shape
    assert c == 3 and h % 2 == 0 and w % 2 == 0, f"H.264 requires even RGB dims, got {(t, h, w, c)}"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"crf": "18", "preset": "fast", "g": "15"}
        for i in range(t):
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames_rgb[i]), format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _read_video_rgb(path: Path) -> np.ndarray:
    with av.open(str(path)) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    return np.stack(frames, axis=0)


def _format_us_rgb(task: str, us: np.ndarray, us_gain: float) -> np.ndarray:
    if us_gain != 1.0:
        us = np.clip(us.astype(np.float32) * us_gain, 0.0, 255.0).round().astype(np.uint8)
    if task == "guidance":
        assert us.ndim == 3, f"Expected (T, H, W) guidance US, got {us.shape}"
        return np.repeat(us[..., None], 3, axis=-1)
    assert us.ndim == 5 and us.shape[1] == 5, f"Expected (T, 5, H, W, 3) surgery US, got {us.shape}"
    # Tile 5 parallel slices side-by-side and 2x upsample -> even dims (100x370x3)
    strips = np.concatenate([us[:, k] for k in range(5)], axis=2)  # (T, H, 5*W, 3)
    h, w = strips.shape[1] * 2, strips.shape[2] * 2
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in strips], axis=0)


def _process_episode(job):
    npz_path, ep_idx, global_start, task, fps, us_gain, out_dir, chunks_size = job
    chunk = ep_idx // chunks_size
    tpv_src = npz_path.with_name(npz_path.stem + "_tpv.mp4")
    wrist_src = npz_path.with_name(npz_path.stem + "_wrist.mp4")

    data = np.load(npz_path, allow_pickle=False)
    us_rgb = _format_us_rgb(task, data["us"], us_gain)
    tpv_rgb = _read_video_rgb(tpv_src)
    wrist_rgb = _read_video_rgb(wrist_src)
    act = data["action"].astype(np.float32)
    state = np.concatenate(
        [data["joint_pos"].astype(np.float32), data["eef_pose"].astype(np.float32), data["obs_state"].astype(np.float32)],
        axis=-1,
    )
    T = len(act)
    assert len(tpv_rgb) == T and len(wrist_rgb) == T and len(us_rgb) == T and len(state) == T, (
        f"Length mismatch in {npz_path}: tpv={len(tpv_rgb)} wrist={len(wrist_rgb)} us={len(us_rgb)} act={T}"
    )

    _encode_h264(out_dir / f"videos/chunk-{chunk:03d}/observation.images.tpv_camera/episode_{ep_idx:06d}.mp4", tpv_rgb, fps)
    _encode_h264(out_dir / f"videos/chunk-{chunk:03d}/observation.images.wrist_camera/episode_{ep_idx:06d}.mp4", wrist_rgb, fps)
    _encode_h264(out_dir / f"videos/chunk-{chunk:03d}/observation.images.ultrasound/episode_{ep_idx:06d}.mp4", us_rgb, fps)

    pq_path = out_dir / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "observation.state": [row.tolist() for row in state],
            "action": [row.tolist() for row in act],
            "timestamp": (np.arange(T, dtype=np.float32) / float(fps)),
            "frame_index": np.arange(T, dtype=np.int64),
            "episode_index": np.full(T, ep_idx, dtype=np.int64),
            "index": np.arange(global_start, global_start + T, dtype=np.int64),
            "task_index": np.zeros(T, dtype=np.int64),
            "next.done": np.array([i == T - 1 for i in range(T)], dtype=bool),
        }
    )
    df.to_parquet(pq_path, index=False)

    gt_keys = sorted(k for k in data.files if k.startswith("gt_"))
    if gt_keys:
        gt_path = out_dir / f"gt/chunk-{chunk:03d}/episode_{ep_idx:06d}.npz"
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        gt_arrays = {k: data[k] for k in gt_keys}
        for k, arr in gt_arrays.items():
            if k != "gt_traj_geom":
                assert len(arr) == T, f"GT length mismatch in {npz_path} for {k}: {len(arr)} vs {T}"
        np.savez_compressed(gt_path, **gt_arrays)

    return ep_idx, T, tpv_rgb.shape[1:], wrist_rgb.shape[1:], us_rgb.shape[1:], state.shape[1], act.shape[1], gt_keys


def _video_feat(shape_hwc, fps):
    h, w, c = map(int, shape_hwc)
    return {
        "dtype": "video",
        "shape": [h, w, c],
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": h, "video.width": w, "video.codec": "h264",
            "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
            "video.fps": fps, "video.channels": c, "has_audio": False,
        },
    }


def _generate_gr00t_stats(out_dir: Path, task: str, workers: int):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if task == "guidance":
        import sonogym_guidance_config  # noqa: F401 - registers NEW_EMBODIMENT
    else:
        import sonogym_surgery_config  # noqa: F401 - registers NEW_EMBODIMENT
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.stats import (
        LE_ROBOT_TEMPORAL_STATS_FILENAME,
        calculate_temporal_percentile_stats_parallel,
        generate_rel_stats,
        generate_stats,
    )
    from gr00t.data.types import EmbodimentTag
    from gr00t.data.utils import to_json_serializable

    tag = EmbodimentTag.NEW_EMBODIMENT
    generate_stats(out_dir)
    generate_rel_stats(out_dir, tag)
    temporal = calculate_temporal_percentile_stats_parallel(
        out_dir, modality_configs=MODALITY_CONFIGS[tag.value], skip_video=True, num_workers=workers, embodiment_tag=tag
    )
    with open(out_dir / LE_ROBOT_TEMPORAL_STATS_FILENAME, "w") as f:
        json.dump(to_json_serializable(temporal), f, indent=4)


def main():
    args = parse_args()
    meta = json.loads((args.raw_dir / "rollout_meta.json").read_text())
    task, us_mode, fps = meta["task"], meta["us_mode"], int(meta["fps"])
    pre_gain = float(meta["us_gain"])
    post_gain = float(args.us_gain)
    assert pre_gain > 0 and post_gain > 0, f"Invalid US gain: pre={pre_gain} post={post_gain}"
    total_us_gain = pre_gain * post_gain
    npz_files = sorted(args.raw_dir.glob("ep_*.npz"))
    assert npz_files, f"No ep_*.npz found in {args.raw_dir}"

    kept_by_pt = {}
    for p in npz_files:
        d = np.load(p, allow_pickle=False)
        m = json.loads(str(d["metrics"]))
        if _passes_filter(task, m, args):
            pt = m.get("patient", "unknown")
            bucket = kept_by_pt.setdefault(pt, [])
            if args.max_per_patient > 0 and len(bucket) >= args.max_per_patient:
                continue
            bucket.append((p, int(len(d["action"]))))
    # Interleave round-robin across patients so episode indices stay balanced even after filtering
    pts_sorted = sorted(kept_by_pt)
    per_patient = {pt: len(kept_by_pt[pt]) for pt in pts_sorted}
    kept, lengths = [], []
    max_bucket = max((len(v) for v in kept_by_pt.values()), default=0)
    for k in range(max_bucket):
        for pt in pts_sorted:
            if k < len(kept_by_pt[pt]):
                p, ln = kept_by_pt[pt][k]
                kept.append(p)
                lengths.append(ln)
    assert kept, f"All {len(npz_files)} episodes filtered out!"
    print(
        f"[build] task={task} us={us_mode} gain={total_us_gain} (pre={pre_gain}, post={post_gain}) "
        f"fps={fps} kept={len(kept)}/{len(npz_files)} per_patient={dict(sorted(per_patient.items()))} total_frames={sum(lengths)}",
        flush=True,
    )

    for sub in ("data", "videos", "gt"):
        if (args.out_dir / sub).exists():
            shutil.rmtree(args.out_dir / sub)

    starts = np.cumsum([0] + lengths[:-1]).tolist()
    jobs = [(p, i, starts[i], task, fps, post_gain, args.out_dir, args.chunks_size) for i, p in enumerate(kept)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = sorted(pool.map(_process_episode, jobs), key=lambda x: x[0])

    _, _, tpv_shp, wrist_shp, us_shp, state_dim, act_dim, gt_keys = results[0]
    total_eps, total_frames = len(results), sum(r[1] for r in results)
    meta_dir = args.out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    with open(meta_dir / "tasks.jsonl", "w") as f:
        f.write(json.dumps({"task_index": 0, "task": TASK_TEXT[task]}) + "\n")
    with open(meta_dir / "episodes.jsonl", "w") as f:
        for ep_idx, length, *_ in results:
            f.write(json.dumps({"episode_index": ep_idx, "tasks": [TASK_TEXT[task]], "length": length}) + "\n")

    modality = {
        "video": {
            "tpv_camera": {"original_key": "observation.images.tpv_camera"},
            "wrist_camera": {"original_key": "observation.images.wrist_camera"},
            "ultrasound": {"original_key": "observation.images.ultrasound"},
        },
        "state": {
            "joint_angles": {"start": 0, "end": 7},
            "eef_pose": {"start": 7, "end": 14},
            "task_state": {"start": 14, "end": state_dim},
        },
        "action": {
            "eef_pose": {"start": 7, "end": 14, "original_key": "observation.state"},
            "delta_action": {"start": 0, "end": act_dim, "original_key": "action"},
        },
    }
    (meta_dir / "modality.json").write_text(json.dumps(modality, indent=2) + "\n")

    info = {
        "codebase_version": "v2.1",
        "robot_type": f"sonogym_{task}",
        "sonogym_us_mode": us_mode,
        "sonogym_us_gain": total_us_gain,
        "sonogym_us_models": meta.get("us_models", []),
        "sonogym_wrist_cam": meta.get("wrist_cam"),
        "sonogym_gt_keys": gt_keys,
        "total_episodes": total_eps,
        "total_frames": total_frames,
        "total_tasks": 1,
        "chunks_size": args.chunks_size,
        "total_chunks": (total_eps - 1) // args.chunks_size + 1,
        "total_videos": total_eps * 3,
        "fps": fps,
        "splits": {"train": f"0:{total_eps}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [state_dim], "names": None},
            "action": {"dtype": "float32", "shape": [act_dim], "names": None},
            "observation.images.tpv_camera": _video_feat(tpv_shp, fps),
            "observation.images.wrist_camera": _video_feat(wrist_shp, fps),
            "observation.images.ultrasound": _video_feat(us_shp, fps),
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")

    if not args.skip_stats:
        _generate_gr00t_stats(args.out_dir, task, args.workers)
    print(f"[build] done -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
