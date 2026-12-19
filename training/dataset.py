"""LeRobot v2.1 dataset loader for ACT and Diffusion Policy training on SonoGym.

Reads parquet state/action trajectories + H.264 MP4 camera frames (via `torchcodec`)
and precomputed `meta/stats.json`. Supports optional in-RAM uint8 video preloading
(`preload_ram=True`, ideal for single-modality US training on high-RAM H100 nodes).
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

DEFAULT_CAMERAS = ("tpv_camera", "wrist_camera", "ultrasound")
DEFAULT_CAM_SIZES = {
    "tpv_camera": (240, 320),
    "wrist_camera": (240, 320),
    "ultrasound": None,  # Keep native dataset HxW
}


def load_dataset_meta(dataset_dir: Path, cameras: tuple[str, ...] = DEFAULT_CAMERAS, cam_sizes: dict | None = None) -> dict:
    dataset_dir = Path(dataset_dir)
    info = json.loads((dataset_dir / "meta/info.json").read_text())
    stats = json.loads((dataset_dir / "meta/stats.json").read_text())
    sizes = dict(DEFAULT_CAM_SIZES) if cam_sizes is None else dict(cam_sizes)

    cam_shapes = {}
    for cam in cameras:
        key = f"observation.images.{cam}"
        assert key in info["features"], f"Missing camera feature {key} in {dataset_dir}"
        h, w, _ = info["features"][key]["shape"]
        target = sizes.get(cam)
        cam_shapes[cam] = tuple(target) if target is not None else (int(h), int(w))

    return {
        "dataset_dir": str(dataset_dir),
        "robot_type": info["robot_type"],
        "fps": int(info["fps"]),
        "chunks_size": int(info["chunks_size"]),
        "total_episodes": int(info["total_episodes"]),
        "state_dim": int(info["features"]["observation.state"]["shape"][0]),
        "action_dim": int(info["features"]["action"]["shape"][0]),
        "cameras": list(cameras),
        "cam_shapes": cam_shapes,
        "stats": {
            "state": stats["observation.state"],
            "action": stats["action"],
        },
    }


def _decode_full_video_uint8(vpath: str, target_hw: tuple[int, int]) -> torch.Tensor:
    from torchcodec.decoders import VideoDecoder

    dec = VideoDecoder(vpath, dimension_order="NCHW")
    frames = dec.get_frames_in_range(0, len(dec)).data  # uint8 (T, 3, H, W)
    th, tw = target_hw
    if frames.shape[-2] != th or frames.shape[-1] != tw:
        frames = F.interpolate(frames.float(), size=(th, tw), mode="bilinear", align_corners=False).round().to(torch.uint8)
    return frames


class SonoGymLeRobotDataset(Dataset):
    """Windowed episode dataset returning `(n_obs_steps, ...)` images/states and `(horizon, act_dim)` actions."""

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        n_obs_steps: int,
        horizon: int,
        cameras: tuple[str, ...] = DEFAULT_CAMERAS,
        cam_sizes: dict | None = None,
        max_episodes: int = 0,
        preload_ram: bool = False,
        preload_workers: int = 12,
        decoder_cache_size: int = 48,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.n_obs_steps = int(n_obs_steps)
        self.horizon = int(horizon)
        self.meta = load_dataset_meta(self.dataset_dir, cameras=cameras, cam_sizes=cam_sizes)
        self.cameras = tuple(self.meta["cameras"])
        self.cam_shapes = self.meta["cam_shapes"]
        self.chunks_size = self.meta["chunks_size"]
        self.preload_ram = bool(preload_ram)
        self.decoder_cache_size = int(decoder_cache_size)
        self._decoders: OrderedDict[str, object] = OrderedDict()

        ep_lines = (self.dataset_dir / "meta/episodes.jsonl").read_text().splitlines()
        episodes = [json.loads(line) for line in ep_lines if line.strip()]
        if max_episodes > 0:
            episodes = episodes[:max_episodes]

        self.ep_indices: list[int] = []
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.sample_map: list[tuple[int, int]] = []

        for local_i, ep in enumerate(episodes):
            ep_idx = int(ep["episode_index"])
            chunk = ep_idx // self.chunks_size
            pq = self.dataset_dir / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
            df = pd.read_parquet(pq, columns=["observation.state", "action"])
            st = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
            ac = np.stack(df["action"].to_numpy()).astype(np.float32)
            self.ep_indices.append(ep_idx)
            self.states.append(st)
            self.actions.append(ac)
            for t in range(len(ac)):
                self.sample_map.append((local_i, t))

        self.ram_videos: dict[str, list[torch.Tensor]] | None = None
        if self.preload_ram:
            self.ram_videos = {}
            for cam in self.cameras:
                th, tw = self.cam_shapes[cam]
                paths = [
                    str(self.dataset_dir / f"videos/chunk-{ep_idx // self.chunks_size:03d}/observation.images.{cam}/episode_{ep_idx:06d}.mp4")
                    for ep_idx in self.ep_indices
                ]
                with ThreadPoolExecutor(max_workers=preload_workers) as pool:
                    vids = list(pool.map(lambda p: _decode_full_video_uint8(p, (th, tw)), paths))
                gb = sum(v.numel() for v in vids) / (1024**3)
                print(f"[dataset] preloaded {len(vids)} eps of {cam} ({th}x{tw}) -> {gb:.2f} GB RAM", flush=True)
                self.ram_videos[cam] = vids

    def __len__(self) -> int:
        return len(self.sample_map)

    def _get_decoder(self, path: str):
        from torchcodec.decoders import VideoDecoder

        dec = self._decoders.get(path)
        if dec is not None:
            self._decoders.move_to_end(path)
            return dec
        dec = VideoDecoder(path, dimension_order="NCHW")
        self._decoders[path] = dec
        if len(self._decoders) > self.decoder_cache_size:
            self._decoders.popitem(last=False)
        return dec

    def _read_frames(self, local_i: int, ep_idx: int, cam: str, frame_ids: list[int]) -> torch.Tensor:
        if self.ram_videos is not None:
            return self.ram_videos[cam][local_i][frame_ids].float().div_(255.0)
        chunk = ep_idx // self.chunks_size
        vpath = str(self.dataset_dir / f"videos/chunk-{chunk:03d}/observation.images.{cam}/episode_{ep_idx:06d}.mp4")
        dec = self._get_decoder(vpath)
        imgs = dec.get_frames_at(indices=frame_ids).data.float().div_(255.0)
        th, tw = self.cam_shapes[cam]
        if imgs.shape[-2] != th or imgs.shape[-1] != tw:
            imgs = F.interpolate(imgs, size=(th, tw), mode="bilinear", align_corners=False)
        return imgs

    def __getitem__(self, idx: int) -> dict:
        local_i, t = self.sample_map[idx]
        ep_idx = self.ep_indices[local_i]
        st_ep = self.states[local_i]
        ac_ep = self.actions[local_i]
        ep_len = len(ac_ep)

        obs_ids = [max(0, t - (self.n_obs_steps - 1 - k)) for k in range(self.n_obs_steps)]
        act_ids = [min(ep_len - 1, t + k) for k in range(self.horizon)]
        action_is_pad = np.array([t + k >= ep_len for k in range(self.horizon)], dtype=np.bool_)

        item = {
            "state": torch.from_numpy(st_ep[obs_ids]),  # (n_obs_steps, state_dim)
            "action": torch.from_numpy(ac_ep[act_ids]),  # (horizon, act_dim)
            "action_is_pad": torch.from_numpy(action_is_pad),  # (horizon,)
        }
        for cam in self.cameras:
            item[f"image.{cam}"] = self._read_frames(local_i, ep_idx, cam, obs_ids)  # (n_obs_steps, 3, H, W)
        return item
