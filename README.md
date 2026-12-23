# MAPS: Multimodal Anatomical Perception for Robotic Surgical Navigation

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1%2Bcu128-ee4c2c.svg)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Backbone-GR00T--H-76b900.svg)](https://github.com/NVIDIA-Medtech/GR00T-H)

MAPS builds upon [NVIDIA-Medtech/GR00T-H](https://github.com/NVIDIA-Medtech/GR00T-H) for multimodal anatomical perception in robotic surgical navigation.

## Environment Setup

Tested on Linux `x86_64` with NVIDIA GPUs (CUDA 12.8+ driver), Conda, `git` + `git-lfs`, and `ffmpeg` (required by `torchcodec`).

### 1. Clone the Repository

```bash
git lfs install
git clone https://github.com/AIGeeksGroup/MAPS.git
cd MAPS
```

### 2. Create Conda Environment & Install Dependencies

Dependencies are locked in [`src/GR00T-H/uv.lock`](src/GR00T-H/uv.lock) (Python `3.10`, PyTorch `2.7.1+cu128`, and a prebuilt `flash-attn==2.7.4.post1` wheel — no source build required):

```bash
conda create -y -n MAPS python=3.10 pip
conda activate MAPS
pip install --upgrade pip setuptools wheel uv

# Export locked dependencies from uv.lock and install into MAPS
(cd src/GR00T-H && uv export --frozen --no-emit-project --no-dev --quiet \
    --format requirements-txt -o /tmp/gr00t_h_req.txt)

uv pip install --python "$(which python)" \
    --index https://pypi.org/simple \
    --index https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-first-match \
    --no-deps \
    -r /tmp/gr00t_h_req.txt

uv pip install --python "$(which python)" --no-deps -e src/GR00T-H
rm -f /tmp/gr00t_h_req.txt
```

### 3. Verify Installation

```bash
python -c "
import torch, torchvision, transformers, diffusers, flash_attn, gr00t, open_h
print('torch:', torch.__version__, '| cuda:', torch.version.cuda, '| gpu:', torch.cuda.is_available())
print('flash_attn:', flash_attn.__version__)
print('gr00t:', gr00t.__file__)
print('open_h:', open_h.__file__)
"
```

Expected: `torch: 2.7.1+cu128`, `flash_attn: 2.7.4.post1`, and `gr00t`/`open_h` resolved from `src/GR00T-H/`.

> **Note:** If `torchcodec` reports missing FFmpeg libraries, install FFmpeg via `sudo apt-get install -y ffmpeg` or `conda install -y -c conda-forge ffmpeg`.

## Data Preparation

See [`data_preprocessing/README.md`](data_preprocessing/README.md) for the SonoGym rollout, LeRobot v2.1 conversion, and GR00T-H statistics generation pipeline.

All recorded datasets are stored under `data_preprocessing/data/`:

- Raw rollouts (synced from AutoDL): `data_preprocessing/data/raw/<dataset_name>/`
- GR00T-H LeRobot v2.1 datasets (with `gt/` anatomical ground-truth sidecars): `data_preprocessing/data/lerobot/<dataset_name>/`
  - Task 1 (Navigation, MB, `P5`): `data_preprocessing/data/lerobot/guidance_mb_p5/`
  - Task 3 (Surgery, MB, `P5`): `data_preprocessing/data/lerobot/surgery_mb_p5/`
  - Task 1 (Navigation, LB, `P5`, 4 Pix2Pix): `data_preprocessing/data/lerobot/guidance_lb_p5/`
  - Task 3 (Surgery, LB, `P5`, 4 Pix2Pix): `data_preprocessing/data/lerobot/surgery_lb_p5/`

All 4 packaged LeRobot v2.1 datasets (~7.4 GiB total) are published on GitHub Releases ([`v0.3-datasets`](https://github.com/AIGeeksGroup/SurgKit/releases/tag/v0.3-datasets)):

```bash
mkdir -p _dl_datasets data_preprocessing/data/lerobot
BASE=https://github.com/AIGeeksGroup/SurgKit/releases/download/v0.3-datasets
for f in \
    SHA256SUMS.txt \
    guidance_mb_p5.tar guidance_lb_p5.tar \
    surgery_mb_p5.tar.part00 surgery_mb_p5.tar.part01 \
    surgery_lb_p5.tar.part00 surgery_lb_p5.tar.part01; do
    curl -fL "$BASE/$f" -o "_dl_datasets/$f"
done
(cd _dl_datasets && sha256sum -c SHA256SUMS.txt)
tar -xf _dl_datasets/guidance_mb_p5.tar -C data_preprocessing/data/lerobot
tar -xf _dl_datasets/guidance_lb_p5.tar -C data_preprocessing/data/lerobot
cat _dl_datasets/surgery_mb_p5.tar.part* | tar -xf - -C data_preprocessing/data/lerobot
cat _dl_datasets/surgery_lb_p5.tar.part* | tar -xf - -C data_preprocessing/data/lerobot
rm -rf _dl_datasets
```

## Pretrained Baseline Checkpoints

Official SonoGym-aligned **MB-P5** and **LB-P5** ACT and Diffusion Policy checkpoints (all 8 files matching `paper/MICCAI-2027-main.tex` Tables 1 & 2) are published on GitHub Releases ([`v0.2-baselines`](https://github.com/AIGeeksGroup/SurgKit/releases/tag/v0.2-baselines)):

```bash
mkdir -p ckpts
BASE=https://github.com/AIGeeksGroup/SurgKit/releases/download/v0.2-baselines
for f in \
    act_guidance_mb_p5_250k.pt act_surgery_mb_p5_250k.pt \
    diffusion_guidance_mb_p5_100k.pt diffusion_surgery_mb_p5_100k.pt \
    act_guidance_lb_p5_250k.pt act_surgery_lb_p5_250k.pt \
    diffusion_guidance_lb_p5_100k.pt diffusion_surgery_lb_p5_100k.pt; do
    curl -fL "$BASE/$f" -o "ckpts/$f"
done
```

See [`training/README.md`](training/README.md) and [`eval/README.md`](eval/README.md) for training and closed-loop evaluation instructions.
