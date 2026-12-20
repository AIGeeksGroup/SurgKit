#!/usr/bin/env python
"""Train ACT policy on a SonoGym LeRobot v2.1 dataset (`MAPS` conda env).

H100 compute optimizations (enabled by default on CUDA):
  - `GPUEpisodeBatcher` (`--preload_ram`): contiguous uint8 videos in H100 VRAM, zero DataLoader/PCIe overhead
  - `bf16` autocast (H100 Tensor Cores) + `torch.compile` (Triton fusion) + `AdamW(fused=True)`
  - Zero per-step GPU->CPU syncs (accumulates GPU scalar metrics; `.item()` only every `--log_freq`)
  - Surgery 5-slice US pre-downsampled once to 50x185 (8.7 GB VRAM) + single batched ResNet18 forward

Usage:
    python training/train_act.py --preload_ram \
        --dataset data_preprocessing/data/lerobot/surgery_mb_p5 \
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
from dataset import DEFAULT_CAMERAS, DEFAULT_CAM_SIZES, GPUEpisodeBatcher, SonoGymLeRobotDataset, load_dataset_meta


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--sonogym_preset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strict SonoGym paper ACT setup (US-only + exact hyperparams; default on, --no-sonogym_preset for 3-cam)",
    )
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
    ap.add_argument(
        "--preload_ram",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Preload uint8 videos into GPU VRAM (or RAM if >48GB)",
    )
    ap.add_argument("--no_bf16", action="store_true", help="Disable bfloat16 autocast")
    ap.add_argument("--no_compile", action="store_true", help="Disable torch.compile")
    ap.add_argument("--num_workers", type=int, default=8)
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

    cam_sizes = dict(DEFAULT_CAM_SIZES)
    if split_us > 1:
        uh, uw = probe_meta["cam_shapes"]["ultrasound"]
        cam_sizes["ultrasound"] = (uh // 2, uw // 2)  # 100x370 -> 50x185 once at load (4x smaller, exact 5x 50x37)

    if args.preload_ram:
        batcher = GPUEpisodeBatcher(
            args.dataset,
            n_obs_steps=1,
            horizon=args.chunk_size,
            device=device,
            cameras=cameras,
            cam_sizes=cam_sizes,
            max_episodes=args.max_episodes,
        )
        meta = batcher.meta
        n_frames = len(batcher)
        batch_iter = batcher.iter_batches(args.batch_size)
    else:
        ds = SonoGymLeRobotDataset(
            args.dataset,
            n_obs_steps=1,
            horizon=args.chunk_size,
            cameras=cameras,
            cam_sizes=cam_sizes,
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
    orig_model = ACTPolicy(cfg, meta["stats"]).to(device)
    model = torch.compile(orig_model) if use_compile else orig_model
    n_params = sum(p.numel() for p in orig_model.parameters()) / 1e6
    print(
        f"[act] dataset={args.dataset} robot={meta['robot_type']} frames={n_frames} cams={cfg.cameras} "
        f"shapes={cfg.cam_shapes} split_us={split_us} state_dim={eff_state_dim} (slice={state_slice}) "
        f"pretrained={pretrained} chunk={args.chunk_size} bs={args.batch_size} lr={args.lr} steps={args.steps} "
        f"bf16={use_bf16} compile={use_compile} params={n_params:.2f}M device={device}",
        flush=True,
    )

    backbone_params = [p for n, p in orig_model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    other_params = [p for n, p in orig_model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": other_params, "lr": args.lr}, {"params": backbone_params, "lr": args.lr_backbone}],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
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
                    "cam_shapes": {k: list(v) for k, v in cfg.cam_shapes.items()},
                    "state_slice": state_slice,
                    "state_dim": eff_state_dim,
                    "split_us_slices": split_us,
                    "pretrained_backbone": pretrained,
                    "bf16": use_bf16,
                    "compile": use_compile,
                },
            },
            indent=2,
        )
        + "\n"
    )

    orig_model.train()
    acc = {k: torch.zeros((), device=device) for k in ("loss", "l1", "kl")}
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

        for k in acc:
            acc[k].add_(logs[k])
        n_acc += 1

        if step % args.log_freq == 0 or step == args.steps:
            dt = time.time() - t0
            msg = " ".join(f"{k}={acc[k].item() / n_acc:.4f}" for k in acc)
            print(f"[act] step {step}/{args.steps} | {msg} | {step / dt:.1f} it/s | elapsed {dt:.1f}s", flush=True)
            for k in acc:
                acc[k].zero_()
            n_acc = 0

        if step % args.save_freq == 0 or step == args.steps:
            extra = {"step": step, "dataset": str(args.dataset), "robot_type": meta["robot_type"]}
            ckpt = orig_model.export_checkpoint(extra)
            _atomic_save(ckpt, args.out / f"step_{step:06d}.pt")
            _atomic_save(ckpt, args.out / "latest.pt")
            print(f"[act] saved checkpoint at step {step} -> {args.out / 'latest.pt'}", flush=True)


if __name__ == "__main__":
    main()
