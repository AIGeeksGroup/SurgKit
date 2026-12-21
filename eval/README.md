# Closed-Loop Evaluation (`eval/`)

Closed-loop evaluation scripts for SonoGym **Task 1 (Robotic Ultrasound Navigation)** and **Task 3 (Ultrasound-Guided Robotic Surgery)**, matching Tables 1 & 2 of `paper/MICCAI-2027-main.tex`.

Source scripts live in this repository (Git-tracked) and are synced to the AutoDL RTX 4090 D server for execution inside Isaac Sim 6.2 + IsaacLab 3.0 (`sg6`).

## Files

- `sonogym_eval.py` — Shared evaluation runner enforcing one protocol across all methods:
  - Settings: `mb_idt` (`conv`, `P5`), `mb_odt` (`conv`, `s0010`), `lb_idt` (`net`, `P5`, 4 Pix2Pix models), `lb_odt` (`net`, `P5`, unseen 5th Pix2Pix model)
  - 100 trials, `seed=10000`, 60 Hz horizon: `300` steps (Task 1) / `420` steps (Task 3)
  - Identical `yaw_max=3.5` patch, `DEFAULT_US_GAIN`, and TPV/wrist camera mounts as `data_preprocessing/rollout_sim.py`
  - Exact Copy-EEF (`eef_pose` 7D base-frame target) → SonoGym 60 Hz action conversion + GR00T-compatible ZMQ client
- `eval_expert.py` — Privileged SonoGym `ExpertGuidance` / `ExpertSurgery`
- `eval_act.py` — ACT baseline (loads self-contained `.pt` from `training/train_act.py` directly in `sg6`, or optional `--host/--port`)
- `eval_diffusion.py` — Diffusion Policy baseline (loads self-contained `.pt` from `training/train_diffusion.py` directly in `sg6`, or optional `--host/--port`)
- `eval_gr00t.py` — GR00T-H VLA baseline via ZMQ `PolicyServer`
- `eval_maps.py` — MAPS (Ours) via ZMQ `PolicyServer`
- `check_eval.py` — Offline self-check for math, US formatting, ZMQ wire compatibility, and metric summaries

## Sync & Run on AutoDL 4090

```bash
# 1. Sync eval/ and baseline model defs from hai to AutoDL 4090
rsync -av -e 'ssh -p 34444' --exclude='__pycache__' eval/ \
    root@connect.westb.seetacloud.com:/root/autodl-tmp/eval/
rsync -av -e 'ssh -p 34444' training/act.py training/diffusion.py \
    root@connect.westb.seetacloud.com:/root/autodl-tmp/training/

# 2. On AutoDL 4090: activate sg6
cd /root/autodl-tmp/eval && source /root/autodl-tmp/.autodl/work/env6.sh

# Privileged Expert (headless, reproduces Tables 1 & 2 reference rows)
python eval_expert.py --task guidance --setting mb_idt --out results/expert_guidance_mb_idt.json
python eval_expert.py --task guidance --setting mb_odt --out results/expert_guidance_mb_odt.json
python eval_expert.py --task surgery  --setting mb_idt --out results/expert_surgery_mb_idt.json
python eval_expert.py --task surgery  --setting mb_odt --out results/expert_surgery_mb_odt.json

# GR00T-H / MAPS (requires PolicyServer running on --port 5555, plus pyzmq + msgpack in sg6)
python eval_gr00t.py --task guidance --setting mb_idt --port 5555 --out results/gr00t_guidance_mb_idt.json
python eval_maps.py  --task surgery  --setting mb_idt --port 5555 --out results/maps_surgery_mb_idt.json

# ACT / Diffusion (directly loads self-contained .pt from training/ inside sg6 — no server needed)
# Defaults match paper/MICCAI-2027-main.tex: ACT uses --temporal_ensemble_coeff 0.01; Diffusion uses --exec_horizon 4.
python eval_act.py       --task guidance --setting mb_idt --ckpt /root/autodl-tmp/ckpts/act_guidance_mb_p5_250k.pt       --out results/act_guidance_mb_idt_te.json
python eval_diffusion.py --task surgery  --setting mb_idt --ckpt /root/autodl-tmp/ckpts/diffusion_surgery_mb_p5_100k.pt  --out results/diffusion_surgery_mb_idt_h4.json
```

## Verified Paper Reproduction (AutoDL RTX 4090 D, 100 trials, `seed=10000`)

All 8 pretrained MB & LB baseline checkpoints are hosted in GitHub Release [`v0.2-baselines`](https://github.com/AIGeeksGroup/SurgKit/releases/tag/v0.2-baselines).

| Table / Setting | Method | Checkpoint | Metric Reproduction (`MICCAI-2027-main.tex`) |
|---|---|---|---|
| Table 1 `mb_idt` | Expert | — | Pos `0.03 ± 0.05` mm, Rot `0.01 ± 0.01` deg |
| Table 1 `mb_odt` | Expert | — | Pos `0.07 ± 0.05` mm, Rot `0.01 ± 0.02` deg |
| Table 1 `mb_idt` / `mb_odt` | ACT (`TE=0.01`) | `act_guidance_mb_p5_250k.pt` | IDT `5.84 ± 4.51` mm / `2.18 ± 2.18` deg · ODT `18.54 ± 5.80` mm / `5.80 ± 6.20` deg |
| Table 1 `mb_idt` / `mb_odt` | Diffusion (`Ta=4`) | `diffusion_guidance_mb_p5_100k.pt` | IDT `0.29 ± 0.15` mm / `0.14 ± 0.10` deg · ODT `12.40 ± 12.95` mm / `8.49 ± 4.99` deg |
| Table 1 `lb_idt` / `lb_odt` | ACT (`TE=0.01`) | `act_guidance_lb_p5_250k.pt` | IDT `28.34 ± 20.10` mm / `12.82 ± 7.37` deg · ODT `50.92 ± 28.55` mm / `20.03 ± 3.21` deg |
| Table 1 `lb_idt` / `lb_odt` | Diffusion (`Ta=4`) | `diffusion_guidance_lb_p5_100k.pt` | IDT `4.32 ± 12.90` mm / `5.03 ± 7.53` deg · ODT `41.29 ± 30.13` mm / `17.50 ± 6.89` deg |
| Table 2 `mb_idt` | Expert | — | Side `0.07 ± 0.14` mm, Insert `0.20 ± 1.26` mm, Rot `0.74 ± 0.47` deg, Safe `100.0 ± 0.0` % |
| Table 2 `mb_idt` / `mb_odt` | ACT (`TE=0.01`) | `act_surgery_mb_p5_250k.pt` | IDT `6.12 / 2.73 / 2.74 / 88.6%` · ODT `14.77 / 7.23 / 10.25 / 62.3%` |
| Table 2 `mb_idt` / `mb_odt` | Diffusion (`Ta=4`) | `diffusion_surgery_mb_p5_100k.pt` | IDT `10.18 / 5.59 / 2.78 / 80.3%` · ODT `30.14 / 9.60 / 10.39 / 61.7%` |
| Table 2 `lb_idt` / `lb_odt` | ACT (`TE=0.01`) | `act_surgery_lb_p5_250k.pt` | IDT `7.24 / 3.00 / 2.65 / 85.4%` · ODT `12.06 / 4.58 / 4.35 / 73.9%` |
| Table 2 `lb_idt` / `lb_odt` | Diffusion (`Ta=4`) | `diffusion_surgery_lb_p5_100k.pt` | IDT `6.71 / 4.17 / 2.38 / 84.0%` · ODT `23.14 / 11.11 / 6.28 / 65.0%` |
