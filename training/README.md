# Training Baselines (`training/`)

Faithful PyTorch + torchvision implementations of **ACT** (Zhao et al., RSS 2023) and **Diffusion Policy** (Chi et al., RSS 2023) matched to SonoGym's LeRobot configs and our LeRobot v2.1 datasets (`data_preprocessing/data/lerobot/<name>/`).

Both models use only `torch` and `torchvision`, so they:
1. Train directly in the existing `MAPS` conda environment on `hai` H100 nodes (no extra conda env or conflicting `lerobot` pin).
2. Export self-contained `.pt` checkpoints (architecture config + normalization stats + weights) that load **directly** in AutoDL 4090's `sg6` environment via `eval/eval_act.py` and `eval/eval_diffusion.py` without any policy server.

## Files

- `dataset.py` — Fast LeRobot v2.1 loader (parquet + `torchcodec` MP4 decoding + `meta/stats.json`).
- `act.py` — ACT (`ResNet18` + 2D sinusoidal pos emb + 4-layer CVAE + 4-layer Transformer encoder + decoder + `MEAN_STD` norm).
- `diffusion.py` — Diffusion Policy (`ResNet18` with GroupNorm + SpatialSoftmax 32 keypoints + 1D Conditional UNet `[512, 1024, 2048]` with FiLM + exact `squaredcos_cap_v2` 100-step DDPM + `MIN_MAX` norm).
- `train_act.py` / `train_diffusion.py` — Single-GPU `bf16` training loops (Diffusion maintains EMA weights for evaluation).
- `run_hai_train.sh` — Slurm H100 job script (`account=eae`, `partition=hai`, `--exclude=haic-hgx-1`, `MAPS` env).
- `check_training.py` — Offline self-check (real dataset batch load, DDPM schedule vs `diffusers.DDPMScheduler`, train + save + reload + eval inference).

## Default Paper Settings (`--sonogym_preset`, enabled by default)

Both `train_act.py` and `train_diffusion.py` default to `--sonogym_preset` so that running them (or `run_hai_train.sh`) with no extra flags reproduces the exact SonoGym-aligned baselines in `paper/MICCAI-2027-main.tex`:

| Method | Task 1 (`guidance_*`) | Task 3 (`surgery_*`) | Training Hyperparams | Eval Default |
|---|---|---|---|---|
| **ACT** | `ultrasound` (`200×150`), `state_dim=0`, ImageNet ResNet18 | `ultrasound` (`50×185` → 5× `50×37`), `task_state` `[14:21]` (7D), scratch ResNet18 | **250k steps**, `bs=8`, `lr=1e-5`, `chunk_size=50`, `kl_weight=10.0`, `bf16` | `--temporal_ensemble_coeff 0.01` |
| **Diffusion Policy** | `ultrasound` (`200×150`), `state_dim=0`, `crop_ratio=1.0`, GroupNorm | `ultrasound` (`50×185` → 5× `50×37`), `task_state` `[14:21]` (7D), `crop_ratio=1.0`, GroupNorm | **100k steps**, `bs=64`, `lr=1e-4`, `To=2`, `H=16`, EMA `0.995`, `bf16` | `--exec_horizon 4` (`Ta=4`) |

Pass `--no-sonogym_preset` only if explicitly running 3-camera (`tpv_camera`, `wrist_camera`, `ultrasound`) + full-state multimodal ablations.

## End-to-End Workflow (Train on `hai` → Eval on AutoDL 4090)

### 1. Train on `hai` (1× H100)

`run_hai_train.sh` already passes `--preload_ram` and uses the default `--sonogym_preset`:

```bash
# ACT on Task 1 (guidance_mb_p5) — 250k steps, bs=8, lr=1e-5 (~1.7h on H100)
JID=$(sbatch --hold --parsable --exclude=haic-hgx-1 training/run_hai_train.sh act data_preprocessing/data/lerobot/guidance_mb_p5)
mkdir -p "runs/$JID" && echo "Train SonoGym-aligned ACT on guidance_mb_p5 (250k steps, bs=8, lr=1e-5)." > "runs/$JID/why.txt"
scontrol release "$JID"

# Diffusion Policy on Task 1 (guidance_mb_p5) — 100k steps, bs=64, lr=1e-4 (~50m on H100)
JID=$(sbatch --hold --parsable --exclude=haic-hgx-1 training/run_hai_train.sh diffusion data_preprocessing/data/lerobot/guidance_mb_p5)
mkdir -p "runs/$JID" && echo "Train SonoGym-aligned Diffusion Policy on guidance_mb_p5 (100k steps, bs=64, lr=1e-4)." > "runs/$JID/why.txt"
scontrol release "$JID"
```

Replace `guidance_mb_p5` with `surgery_mb_p5`, `guidance_lb_p5`, or `surgery_lb_p5` for the remaining Table 1 & Table 2 entries.

### 2. Sync Code & Checkpoint to AutoDL 4090

```bash
rsync -av -e 'ssh -p 34444' --exclude='__pycache__' eval/ root@connect.westb.seetacloud.com:/root/autodl-tmp/eval/
rsync -av -e 'ssh -p 34444' training/act.py training/diffusion.py root@connect.westb.seetacloud.com:/root/autodl-tmp/training/
scp -P 34444 runs/<ACT_JID>/ckpt/latest.pt root@connect.westb.seetacloud.com:/root/autodl-tmp/ckpts/act_guidance_mb_p5_250k.pt
scp -P 34444 runs/<DP_JID>/ckpt/latest.pt  root@connect.westb.seetacloud.com:/root/autodl-tmp/ckpts/diffusion_guidance_mb_p5_100k.pt
```

### 3. Run Closed-Loop Evaluation on AutoDL 4090

`eval_act.py` defaults to `--temporal_ensemble_coeff 0.01`, and `eval_diffusion.py` defaults to `--exec_horizon 4` (matching `paper/MICCAI-2027-main.tex`):

```bash
cd /root/autodl-tmp/eval && source /root/autodl-tmp/.autodl/work/env6.sh
python eval_act.py       --task guidance --setting mb_idt --ckpt /root/autodl-tmp/ckpts/act_guidance_mb_p5_250k.pt       --out results/act_guidance_mb_idt_te.json
python eval_act.py       --task guidance --setting mb_odt --ckpt /root/autodl-tmp/ckpts/act_guidance_mb_p5_250k.pt       --out results/act_guidance_mb_odt_te.json
python eval_diffusion.py --task guidance --setting mb_idt --ckpt /root/autodl-tmp/ckpts/diffusion_guidance_mb_p5_100k.pt --out results/diffusion_guidance_mb_idt_h4.json
python eval_diffusion.py --task guidance --setting mb_odt --ckpt /root/autodl-tmp/ckpts/diffusion_guidance_mb_p5_100k.pt --out results/diffusion_guidance_mb_odt_h4.json
```
