#!/usr/bin/env python
"""Closed-loop SonoGym evaluation for MAPS (Ours) checkpoints via ZMQ PolicyServer.

Shares the exact multimodal observation, Copy-EEF tracking, and metric protocol with `eval_gr00t.py`.

Usage (on AutoDL 4090, after `source /root/autodl-tmp/.autodl/work/env6.sh`):
    python eval_maps.py --task guidance --setting mb_idt --port 5555 \
        --out results/maps_guidance_mb_idt.json
"""
from eval_gr00t import run_gr00t_cli

if __name__ == "__main__":
    run_gr00t_cli("maps")
