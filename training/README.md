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

## End-to-End Workflow (Train on `hai` → Eval on AutoDL 4090)

### 1. Train on `hai` (1× H100)

```bash
# ACT on Task 1 (guidance_mb_p5)
JID=$(sbatch --hold --parsable --exclude=haic-hgx-1 training/run_hai_train.sh act data_preprocessing/data/lerobot/guidance_mb_p5)
mkdir -p "runs/$JID" && echo "Train ACT baseline on guidance_mb_p5 (50k steps, bs=64)." > "runs/$JID/why.txt"
scontrol release "$JID"

# Diffusion Policy on Task 1 (guidance_mb_p5)
JID=$(sbatch --hold --parsable --exclude=haic-hgx-1 training/run_hai_train.sh diffusion data_preprocessing/data/lerobot/guidance_mb_p5)
mkdir -p "runs/$JID" && echo "Train Diffusion Policy baseline on guidance_mb_p5 (60k steps, bs=64)." > "runs/$JID/why.txt"
scontrol release "$JID"
```

Replace `guidance_mb_p5` with `surgery_mb_p5` (and later `guidance_lb_p5` / `surgery_lb_p5`) for the remaining Table 1 & Table 2 entries.

### 2. Sync Code & Checkpoint to AutoDL 4090

```bash
rsync -av -e 'ssh -p 34444' --exclude='__pycache__' eval/ root@connect.westb.seetacloud.com:/root/autodl-tmp/eval/
rsync -av -e 'ssh -p 34444' training/act.py training/diffusion.py root@connect.westb.seetacloud.com:/root/autodl-tmp/training/
scp -P 34444 runs/<JID>/ckpt/latest.pt root@connect.westb.seetacloud.com:/root/autodl-tmp/ckpts/act_guidance_mb_p5.pt
```

### 3. Run Closed-Loop Evaluation on AutoDL 4090

```bash
cd /root/autodl-tmp/eval && source /root/autodl-tmp/.autodl/work/env6.sh
python eval_act.py --task guidance --setting mb_idt --ckpt /root/autodl-tmp/ckpts/act_guidance_mb_p5.pt --out results/act_guidance_mb_idt.json
python eval_act.py --task guidance --setting mb_odt --ckpt /root/autodl-tmp/ckpts/act_guidance_mb_p5.pt --out results/act_guidance_mb_odt.json
```
