#!/usr/bin/env python
"""Train Diffusion Policy on a SonoGym LeRobot v2.1 dataset (`MAPS` conda env).

H100 compute optimizations (enabled by default on CUDA):
  - Optional `GPUEpisodeBatcher` (`--preload_ram`) or uint8 DataLoader (4x less PCIe traffic)
  - `bf16` autocast + `torch.compile` + `AdamW(fused=True)` + fused `torch._foreach_*` EMA
  - Zero per-step GPU->CPU syncs (`.item()` only every `--log_freq`)

Usage:
    python training/train_diffusion.py \
        --dataset data_preprocessing/data/lerobot/guidance_mb_p5 \
        --out runs/<job_id>/ckpt
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from dataset import DEFAULT_CAMERAS, GPUEpisodeBatcher, SonoGymLeRobotDataset
from diffusion import DiffusionConfig, DiffusionPolicy


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cameras", default=",".join(DEFAULT_CAMERAS))
    ap.add_argument("--n_obs_steps", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--n_action_steps", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-6)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--grad_clip", type=float, default=10.0)
    ap.add_argument("--num_inference_steps", type=int, default=100)
    ap.add_argument("--preload_ram", action="store_true", help="Preload uint8 videos into GPU VRAM (or RAM if >48GB)")
    ap.add_argument("--no_bf16", action="store_true")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--log_freq", type=int, default=200)
    ap.add_argument("--save_freq", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max_episodes", type=int, default=0, help="Debug cap; 0 -> all episodes")
    return ap.parse_args()


def _atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def _update_ema(ema_params: list[torch.Tensor], model_params: list[torch.Tensor], decay: float) -> None:
    torch._foreach_mul_(ema_params, decay)
    torch._foreach_add_(ema_params, model_params, alpha=1.0 - decay)


def _iter_dataloader(loader, device):
    while True:
        for batch in loader:
            yield {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda") and (not args.no_bf16)
    use_compile = (device.type == "cuda") and (not args.no_compile)

    cameras = tuple(c.strip() for c in args.cameras.split(",") if c.strip())
    if args.preload_ram:
        batcher = GPUEpisodeBatcher(
            args.dataset,
            n_obs_steps=args.n_obs_steps,
            horizon=args.horizon,
            device=device,
            cameras=cameras,
            max_episodes=args.max_episodes,
        )
        meta = batcher.meta
        n_frames = len(batcher)
        batch_iter = batcher.iter_batches(args.batch_size)
    else:
        ds = SonoGymLeRobotDataset(
            args.dataset,
            n_obs_steps=args.n_obs_steps,
            horizon=args.horizon,
            cameras=cameras,
            max_episodes=args.max_episodes,
        )
        meta = ds.meta
        n_frames = len(ds)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
        )
        batch_iter = _iter_dataloader(loader, device)

    cfg = DiffusionConfig(
        state_dim=meta["state_dim"],
        action_dim=meta["action_dim"],
        cameras=meta["cameras"],
        cam_shapes=meta["cam_shapes"],
        n_obs_steps=args.n_obs_steps,
        horizon=args.horizon,
        n_action_steps=args.n_action_steps,
        num_inference_steps=args.num_inference_steps,
    )
    orig_model = DiffusionPolicy(cfg, meta["stats"]).to(device)
    ema = copy.deepcopy(orig_model).eval()
    ema_params = [p.data for p in ema.parameters()]
    model_params = [p.data for p in orig_model.parameters()]
    model = torch.compile(orig_model) if use_compile else orig_model
    n_params = sum(p.numel() for p in orig_model.parameters()) / 1e6
    print(
        f"[diffusion] dataset={args.dataset} frames={n_frames} cams={cfg.cameras} "
        f"bf16={use_bf16} compile={use_compile} params={n_params:.2f}M device={device}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        orig_model.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )

    def lr_lambda(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        prog = float(s - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train_args.json").write_text(json.dumps({**vars(args), "dataset": str(args.dataset), "out": str(args.out)}, indent=2) + "\n")

    orig_model.train()
    loss_acc = torch.zeros((), device=device)
    n_acc = 0
    t0 = time.time()

    for step in range(1, args.steps + 1):
        batch = next(batch_iter)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss, logs = model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(orig_model.parameters(), args.grad_clip)
        opt.step()
        sched.step()
        _update_ema(ema_params, model_params, args.ema_decay)

        loss_acc.add_(logs["loss"])
        n_acc += 1

        if step % args.log_freq == 0 or step == args.steps:
            dt = time.time() - t0
            lr_now = opt.param_groups[0]["lr"]
            print(
                f"[diffusion] step {step}/{args.steps} | loss={loss_acc.item() / n_acc:.5f} | lr={lr_now:.2e} | {step / dt:.1f} it/s | elapsed {dt:.1f}s",
                flush=True,
            )
            loss_acc.zero_()
            n_acc = 0

        if step % args.save_freq == 0 or step == args.steps:
            extra = {"step": step, "dataset": str(args.dataset), "robot_type": meta["robot_type"], "ema": True}
            ckpt = ema.export_checkpoint(extra)
            _atomic_save(ckpt, args.out / f"step_{step:06d}.pt")
            _atomic_save(ckpt, args.out / "latest.pt")
            print(f"[diffusion] saved EMA checkpoint at step {step} -> {args.out / 'latest.pt'}", flush=True)


if __name__ == "__main__":
    main()
