#!/usr/bin/env python
"""Closed-loop SonoGym evaluation for Diffusion Policy baseline checkpoints.

Directly loads self-contained `.pt` checkpoints produced by `training/train_diffusion.py`
inside AutoDL 4090's `sg6` environment (pure torch + torchvision; no extra server needed).

Usage (on AutoDL 4090, after `source /root/autodl-tmp/.autodl/work/env6.sh`):
    python eval_diffusion.py --task guidance --setting mb_idt \
        --ckpt /root/autodl-tmp/ckpts/diffusion_guidance_mb_p5_100k.pt \
        --out results/diffusion_guidance_mb_idt_h4.json
"""
from eval_act import run_baseline_cli

if __name__ == "__main__":
    run_baseline_cli("diffusion")
