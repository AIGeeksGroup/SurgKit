#!/usr/bin/env python
"""Train ACT policy on a SonoGym LeRobot v2.1 dataset (`MAPS` conda env).

Default preset `--sonogym_preset` strictly matches SonoGym's `train_{guidance,surgery}_act_cfg.json`:
  - Task 1 (`guidance`): `ultrasound` only (200x150x3), no state, ImageNet ResNet18, chunk=50@30Hz (=100@60Hz), bs=8, lr=1e-5, 250k steps
  - Task 3 (`surgery`):  `ultrasound` split to 5x(50x37x3) + 7D task_state [14:21], scratch ResNet18, chunk=50@30Hz, bs=8, lr=1e-5, 250k steps

Usage:
    python training/train_act.py --sonogym_preset \
        --dataset data_preprocessing/data/lerobot/guidance_mb_p5 \
        --out runs/<job_id>/ckpt
"""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from act import ACTConfig, ACTPolicy
from dataset import DEFAULT_CAMERAS, SonoGymLeRobotDataset, load_dataset_meta


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sonogym_preset", action="store_true", help="Strict SonoGym paper ACT setup (US-only + exact hyperparams)")
    ap.add_argument("--cameras", default="")
    ap.add_argument("--state_slice", default="", help="'none' | 'all' | 'start:end' (e.g. '14:21' for surgery 7D task_state)")
    ap.add_argument("--split_us_slices", type=int, default=0, help="0 -> auto (5 for surgery preset, else 1)")
    ap.add_argument("--chunk_size", type=int, default=50, help="30 Hz chunk (50 steps = 1.67s, matching SonoGym 100@60Hz)")
    ap.add_argument("--n_action_steps", type=int, default=50, help="Default closed-loop execution steps per chunk")
    ap.add_argument("--steps", type=int, default=250000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr_backbone", type=float, default=1e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--kl_weight", type=float, default=10.0)
    ap.add_argument("--grad_clip", type=float, default=10.0)
    ap.add_argument("--pretrained_backbone", choices=["auto", "true", "false"], default="auto")
    ap.add_argument("--preload_ram", action="store_true", help="Preload decoded uint8 videos in RAM for max GPU utilization")
    ap.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast (default fp32/TF32 matching SonoGym use_amp=false)")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--log_freq", type=int, default=500)
    ap.add_argument("--save_freq", type=int, default=25000)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max_episodes", type=int, default=0, help="Debug cap; 0 -> all episodes")
    return ap.parse_args()


def _atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _resolve_state_slice(spec: str, raw_state_dim: int) -> tuple[int, tuple[int, int] | None]:
    if spec == "none":
        return 0, None
    if spec == "all":
        return raw_state_dim, None
    s0, s1 = [int(x) for x in spec.split(":")]
    assert 0 <= s0 < s1 <= raw_state_dim, f"Invalid state_slice={spec} for raw_state_dim={raw_state_dim}"
    return s1 - s0, (s0, s1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    probe_meta = load_dataset_meta(args.dataset, cameras=("ultrasound",))
    is_surgery = "surgery" in probe_meta["robot_type"]

    if args.sonogym_preset:
        cameras = tuple(c.strip() for c in args.cameras.split(",") if c.strip()) if args.cameras else ("ultrasound",)
        state_spec = args.state_slice or ("14:21" if is_surgery else "none")
        split_us = args.split_us_slices or (5 if is_surgery else 1)
        pretrained = (not is_surgery) if args.pretrained_backbone == "auto" else (args.pretrained_backbone == "true")
    else:
        cameras = tuple(c.strip() for c in args.cameras.split(",") if c.strip()) if args.cameras else DEFAULT_CAMERAS
        state_spec = args.state_slice or "all"
        split_us = args.split_us_slices or 1
        pretrained = True if args.pretrained_backbone == "auto" else (args.pretrained_backbone == "true")

    ds = SonoGymLeRobotDataset(
        args.dataset,
        n_obs_steps=1,
        horizon=args.chunk_size,
        cameras=cameras,
        max_episodes=args.max_episodes,
        preload_ram=args.preload_ram,
    )
    meta = ds.meta
    eff_state_dim, state_slice = _resolve_state_slice(state_spec, meta["state_dim"])

    cfg = ACTConfig(
        state_dim=eff_state_dim,
        action_dim=meta["action_dim"],
        cameras=meta["cameras"],
        cam_shapes=meta["cam_shapes"],
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        kl_weight=args.kl_weight,
        pretrained_backbone=pretrained,
        state_slice=state_slice,
        split_us_slices=split_us,
    )
    model = ACTPolicy(cfg, meta["stats"]).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[act] dataset={args.dataset} robot={meta['robot_type']} frames={len(ds)} cams={cfg.cameras} "
        f"split_us={split_us} state_dim={eff_state_dim} (slice={state_slice}) pretrained={pretrained} "
        f"chunk={args.chunk_size} bs={args.batch_size} lr={args.lr} steps={args.steps} params={n_params:.2f}M device={device}",
        flush=True,
    )

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": other_params, "lr": args.lr}, {"params": backbone_params, "lr": args.lr_backbone}],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0 if args.preload_ram else args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(not args.preload_ram and args.num_workers > 0),
    )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train_args.json").write_text(
        json.dumps(
            {
                **vars(args),
                "dataset": str(args.dataset),
                "out": str(args.out),
                "resolved": {
                    "cameras": list(cameras),
                    "state_slice": state_slice,
                    "state_dim": eff_state_dim,
                    "split_us_slices": split_us,
                    "pretrained_backbone": pretrained,
                },
            },
            indent=2,
        )
        + "\n"
    )

    model.train()
    step = 0
    t0 = time.time()
    acc = {"loss": 0.0, "l1": 0.0, "kl": 0.0}
    n_acc = 0

    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(args.bf16 and device.type == "cuda")):
                loss, logs = model.compute_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            step += 1
            for k in acc:
                acc[k] += logs[k]
            n_acc += 1

            if step % args.log_freq == 0 or step == args.steps:
                dt = time.time() - t0
                msg = " ".join(f"{k}={acc[k] / n_acc:.4f}" for k in acc)
                print(f"[act] step {step}/{args.steps} | {msg} | {step / dt:.1f} it/s | elapsed {dt:.1f}s", flush=True)
                acc = {k: 0.0 for k in acc}
                n_acc = 0

            if step % args.save_freq == 0 or step == args.steps:
                extra = {"step": step, "dataset": str(args.dataset), "robot_type": meta["robot_type"]}
                ckpt = model.export_checkpoint(extra)
                _atomic_save(ckpt, args.out / f"step_{step:06d}.pt")
                _atomic_save(ckpt, args.out / "latest.pt")
                print(f"[act] saved checkpoint at step {step} -> {args.out / 'latest.pt'}", flush=True)


if __name__ == "__main__":
    main()
