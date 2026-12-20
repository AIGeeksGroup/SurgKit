"""LeRobot v2.1 dataset loader + GPU-resident uint8 batcher for ACT & Diffusion Policy.

Two fast paths (zero CPU float32 bloat):
  1. `GPUEpisodeBatcher` (`preload_ram=True`): decodes uint8 videos once in parallel, concatenates all
     episodes into contiguous `uint8` tensors directly in H100 VRAM (e.g., guidance US = 20.3 GB,
     surgery 5x50x37 US = 8.7 GB), and samples shuffled batches purely via vectorized GPU indexing.
     Zero DataLoader overhead, zero PCIe transfer per step.
  2. `SonoGymLeRobotDataset` (fallback for large multi-cam datasets): returns `uint8` image tensors
     (4x less CPU copy & PCIe bandwidth) so `.float().div_(255.0)` runs on GPU.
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


def _load_episodes_metadata(dataset_dir: Path, chunks_size: int, max_episodes: int):
    ep_lines = (dataset_dir / "meta/episodes.jsonl").read_text().splitlines()
    episodes = [json.loads(line) for line in ep_lines if line.strip()]
    if max_episodes > 0:
        episodes = episodes[:max_episodes]
    ep_indices, states, actions = [], [], []
    for ep in episodes:
        ep_idx = int(ep["episode_index"])
        pq = dataset_dir / f"data/chunk-{ep_idx // chunks_size:03d}/episode_{ep_idx:06d}.parquet"
        df = pd.read_parquet(pq, columns=["observation.state", "action"])
        ep_indices.append(ep_idx)
        states.append(np.stack(df["observation.state"].to_numpy()).astype(np.float32))
        actions.append(np.stack(df["action"].to_numpy()).astype(np.float32))
    return ep_indices, states, actions


class GPUEpisodeBatcher:
    """Contiguous tensor batcher living directly in GPU VRAM (or host RAM if CPU/too large).

    Eliminates DataLoader workers, Python per-sample loops, and PCIe transfers completely.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        n_obs_steps: int,
        horizon: int,
        device: torch.device,
        cameras: tuple[str, ...] = DEFAULT_CAMERAS,
        cam_sizes: dict | None = None,
        action_start_offset: int = 0,
        max_episodes: int = 0,
        preload_workers: int = 12,
        max_gpu_gb: float = 48.0,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.n_obs_steps = int(n_obs_steps)
        self.horizon = int(horizon)
        self.action_start_offset = int(action_start_offset)
        self.device = device
        self.meta = load_dataset_meta(self.dataset_dir, cameras=cameras, cam_sizes=cam_sizes)
        self.cameras = tuple(self.meta["cameras"])
        self.cam_shapes = self.meta["cam_shapes"]
        chunks_size = self.meta["chunks_size"]

        ep_indices, states_list, actions_list = _load_episodes_metadata(self.dataset_dir, chunks_size, max_episodes)
        lengths = [len(a) for a in actions_list]
        self.total_frames = sum(lengths)

        # Decide storage device: H100 VRAM if total uint8 video size <= max_gpu_gb, else pinned host RAM
        est_bytes = sum(self.total_frames * 3 * self.cam_shapes[c][0] * self.cam_shapes[c][1] for c in self.cameras)
        use_gpu_store = device.type == "cuda" and (est_bytes / (1024**3)) <= max_gpu_gb
        store_dev = device if use_gpu_store else torch.device("cpu")

        starts, ends = [], []
        offset = 0
        for ln in lengths:
            starts.append(torch.full((ln,), offset, dtype=torch.long))
            ends.append(torch.full((ln,), offset + ln, dtype=torch.long))
            offset += ln

        self.states = torch.from_numpy(np.concatenate(states_list, axis=0)).to(device)
        self.actions = torch.from_numpy(np.concatenate(actions_list, axis=0)).to(device)
        self.ep_starts = torch.cat(starts).to(device)
        self.ep_ends = torch.cat(ends).to(device)
        self.obs_offsets = torch.arange(-(self.n_obs_steps - 1), 1, dtype=torch.long, device=device).unsqueeze(0)
        self.act_offsets = torch.arange(
            self.action_start_offset, self.action_start_offset + self.horizon, dtype=torch.long, device=device
        ).unsqueeze(0)

        self.videos: dict[str, torch.Tensor] = {}
        self.video_on_gpu = use_gpu_store
        for cam in self.cameras:
            th, tw = self.cam_shapes[cam]
            buf = torch.empty((self.total_frames, 3, th, tw), dtype=torch.uint8, device=store_dev)
            paths = [
                str(self.dataset_dir / f"videos/chunk-{ep_idx // chunks_size:03d}/observation.images.{cam}/episode_{ep_idx:06d}.mp4")
                for ep_idx in ep_indices
            ]
            # Decode in chunks of 64 episodes so host RAM stays low while streaming directly into GPU buffer
            cursor = 0
            with ThreadPoolExecutor(max_workers=preload_workers) as pool:
                for start_i in range(0, len(paths), 64):
                    vids = list(pool.map(lambda p: _decode_full_video_uint8(p, (th, tw)), paths[start_i : start_i + 64]))
                    for v in vids:
                        n = v.shape[0]
                        buf[cursor : cursor + n].copy_(v, non_blocking=True)
                        cursor += n
            assert cursor == self.total_frames
            gb = buf.numel() / (1024**3)
            print(f"[dataset] preloaded {len(ep_indices)} eps of {cam} ({th}x{tw}) -> {gb:.2f} GB on {store_dev}", flush=True)
            self.videos[cam] = buf

    def __len__(self) -> int:
        return self.total_frames

    def iter_batches(self, batch_size: int):
        """Infinite generator yielding randomly shuffled epoch batches directly on `self.device`."""
        while True:
            perm = torch.randperm(self.total_frames, device=self.device)
            n_full = (self.total_frames // batch_size) * batch_size
            for i in range(0, n_full, batch_size):
                t = perm[i : i + batch_size]
                s = self.ep_starts[t].unsqueeze(1)
                e = self.ep_ends[t].unsqueeze(1)
                obs_idx = torch.maximum(t.unsqueeze(1) + self.obs_offsets, s)  # (B, To)
                act_raw = t.unsqueeze(1) + self.act_offsets  # (B, H)
                action_is_pad = (act_raw < s) | (act_raw >= e)
                act_idx = torch.minimum(torch.maximum(act_raw, s), e - 1)

                batch = {
                    "state": self.states[obs_idx],
                    "action": self.actions[act_idx],
                    "action_is_pad": action_is_pad,
                }
                idx_vid = obs_idx if self.video_on_gpu else obs_idx.cpu()
                for cam in self.cameras:
                    imgs = self.videos[cam][idx_vid]
                    if not self.video_on_gpu:
                        imgs = imgs.to(self.device, non_blocking=True)
                    batch[f"image.{cam}"] = imgs  # uint8 (B, To, 3, H, W); cast to float/255 on GPU inside model
                yield batch


class SonoGymLeRobotDataset(Dataset):
    """Streaming episode dataset returning `uint8` `(n_obs_steps, 3, H, W)` images + float32 state/action."""

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        n_obs_steps: int,
        horizon: int,
        cameras: tuple[str, ...] = DEFAULT_CAMERAS,
        cam_sizes: dict | None = None,
        action_start_offset: int = 0,
        max_episodes: int = 0,
        decoder_cache_size: int = 48,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.n_obs_steps = int(n_obs_steps)
        self.horizon = int(horizon)
        self.action_start_offset = int(action_start_offset)
        self.meta = load_dataset_meta(self.dataset_dir, cameras=cameras, cam_sizes=cam_sizes)
        self.cameras = tuple(self.meta["cameras"])
        self.cam_shapes = self.meta["cam_shapes"]
        self.chunks_size = self.meta["chunks_size"]
        self.decoder_cache_size = int(decoder_cache_size)
        self._decoders: OrderedDict[str, object] = OrderedDict()

        self.ep_indices, self.states, self.actions = _load_episodes_metadata(self.dataset_dir, self.chunks_size, max_episodes)
        self.sample_map = [(local_i, t) for local_i, ac in enumerate(self.actions) for t in range(len(ac))]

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

    def _read_frames(self, ep_idx: int, cam: str, frame_ids: list[int]) -> torch.Tensor:
        chunk = ep_idx // self.chunks_size
        vpath = str(self.dataset_dir / f"videos/chunk-{chunk:03d}/observation.images.{cam}/episode_{ep_idx:06d}.mp4")
        dec = self._get_decoder(vpath)
        imgs = dec.get_frames_at(indices=frame_ids).data  # uint8 (To, 3, H, W)
        th, tw = self.cam_shapes[cam]
        if imgs.shape[-2] != th or imgs.shape[-1] != tw:
            imgs = F.interpolate(imgs.float(), size=(th, tw), mode="bilinear", align_corners=False).round().to(torch.uint8)
        return imgs

    def __getitem__(self, idx: int) -> dict:
        local_i, t = self.sample_map[idx]
        ep_idx = self.ep_indices[local_i]
        st_ep = self.states[local_i]
        ac_ep = self.actions[local_i]
        ep_len = len(ac_ep)

        obs_ids = [max(0, t - (self.n_obs_steps - 1 - k)) for k in range(self.n_obs_steps)]
        act_raw = [t + self.action_start_offset + k for k in range(self.horizon)]
        act_ids = [min(ep_len - 1, max(0, i)) for i in act_raw]
        action_is_pad = np.array([not (0 <= i < ep_len) for i in act_raw], dtype=np.bool_)

        item = {
            "state": torch.from_numpy(st_ep[obs_ids]),
            "action": torch.from_numpy(ac_ep[act_ids]),
            "action_is_pad": torch.from_numpy(action_is_pad),
        }
        for cam in self.cameras:
            item[f"image.{cam}"] = self._read_frames(ep_idx, cam, obs_ids)
        return item
