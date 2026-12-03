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
