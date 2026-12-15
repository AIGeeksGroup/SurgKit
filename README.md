# SCOUT: Task-Driven Robotic Ultrasound Scanning for Anatomical Target Localization

This repository accompanies the paper

> **SCOUT: Task-Driven Robotic Ultrasound Scanning for Anatomical Target Localization**
>
> Guohao Huo<sup>1</sup>, Zeyu Zhang<sup>2*</sup>, Jia Li<sup>3</sup>, Hao Tang<sup>2†</sup>
>
> <sup>1</sup> HKUST(GZ)  
> <sup>2</sup> School of Computer Science, Peking University  
> <sup>3</sup> Xuanwu Hospital of Capital Medical University
>
> \*Project lead. † Corresponding author.
>
> ### [Paper](#) | [Website](https://aigeeksgroup.github.io/SurgKit/SCOUT/index.html) | [Models](https://huggingface.co/AIGeeksGroup/SCOUT) | [Dataset](https://huggingface.co/datasets/AIGeeksGroup/SCOUT)

![SCOUT and the simulated L4 target](docs/SCOUT-cover.jpg)

## Overview

SCOUT chooses the next ultrasound view under a limited acquisition budget. During training, we append each feasible candidate independently to the same scan history and measure the change in a fixed localizer's error. At decision time, the scorer ranks motions from tracked poses and slice overlap before the next image is available.

The package supports training and evaluation on 12 processed simulation graphs, plus replay of 60 decisions from the online experiment. It runs on CPU with precomputed image descriptors.

| Evaluation at six observations | Mean L4 error in mm ↓ |
| --- | ---: |
| Internal cross-fitting · contrast supervision | 43.39 |
| Internal cross-fitting · **SCOUT** | **40.20** |
| Internal cross-fitting · current and candidate poses only | 37.64 |
| Internal cross-fitting · atlas guidance | 37.38 |
| Online simulation · random | 46.30 |
| Online simulation · atlas guidance | 41.77 |
| Online simulation · **SCOUT** | **37.07** |

Gain supervision reduced mean error by **3.19 mm** relative to contrast supervision in internal cross-fitting. Atlas guidance performed better in that setting. SCOUT had the lowest mean error among the three online policies at 12 shared starts on three previously used anatomies. All anatomies contributed to development. These experiments concern coarse localization in simulation.

## Repository Structure

```text
.
├── docs/                  Cover and evaluation protocol
├── examples/              Inspect a decision and reproduce online means
├── src/scout/
│   ├── cli.py             Download, verify, replay, train and evaluate
│   ├── data.py            Scan validation, folds and frozen retrieval
│   ├── geometry.py        Pose features, bounded slice overlap and neighbors
│   ├── policy.py          MLP, checkpoint loading and action ranking
│   ├── train.py           Offline replay, centered labels and optimization
│   └── evaluate.py        Rollouts, controls and endpoint metrics
├── tests/test_scout.py    Synthetic tests with no downloads
└── pyproject.toml         Package metadata and dependencies
```

## Quick Start

### 1. Environment Setup

Use Python 3.10 or later. We tested Python 3.12, PyTorch 2.9.1 and NumPy 2.3.5 on CPU.

```bash
git clone --single-branch --branch SCOUT https://github.com/AIGeeksGroup/SurgKit.git
cd SurgKit
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
```

### 2. Download Models and Data

```bash
scout download
scout verify
```

The command downloads the [model](https://huggingface.co/AIGeeksGroup/SCOUT/tree/9d755c56d2cf3965a6a179afc0d8001897edf665) and [dataset](https://huggingface.co/datasets/AIGeeksGroup/SCOUT/tree/fd461bfcb56043c20a5111e97cdd81f49b0a7c1b) snapshots into separate directories and verifies SHA-256 checksums. For offline use, place the snapshots under `models/` and `data/` or specify `--models` and `--data`.

### 3. Inspect the Online Policy

```bash
python examples/decision.py --index 0
scout replay
python examples/online_metrics.py
```

The first example selects node 1234. Replay checks all 60 action choices and scores against the recorded decisions. The metrics example aggregates the recorded trajectories. Neither command launches a simulator.

### 4. Reproduce Internal Cross-Fitting

```bash
scout evaluate --objective gain
scout evaluate --objective quality
scout evaluate --objective current_only
```

The default runs four folds and two seeds. The gain run also evaluates the controls. Use `--fold 0 --seed 17` for a smaller run. See [protocol and interpretation](docs/protocol.md) for how each comparison is defined.

### 5. Train a Scorer

```bash
scout train --objective gain --fold 0 --seed 17 --out runs/trained
scout evaluate --objective gain --fold 0 --seed 17 --models runs/trained --out runs/retrained
```

For a smoke test, add `--epochs 1` to the training command. Omit both fold and seed flags to train the full panel for one objective. Training starts from scratch and may vary with the numerical backend.

## Output Layout

```text
data/     12 NPZ graphs, protocol, manifest, decision traces and CSV tables
models/   24 cross-fitting checkpoints, 1 online checkpoint and config.json
runs/     Per-step JSON results and locally trained Safetensors files
```

## Acknowledgement

We thank the authors of [SonoGym](https://huggingface.co/datasets/yunkao/SonoGym_assets_models) and [DINOv2](https://github.com/facebookresearch/dinov2). The release contains processed research inputs and SCOUT scorer weights. Source meshes, raw scans, simulator binaries and encoder weights are excluded. See the upstream projects for terms governing their assets.
