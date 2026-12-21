<p align="center"><img src="asset/surgkit.gif" alt="SurgKit" width="100%"></p>

<h1 align="center">SurgKit: A Toolbox for Surgical Robotics</h1>


## Highlighted Works

<table>
  <tr>
    <td width="38%" valign="middle">
      <a href="https://aigeeksgroup.github.io/SurgKit/SCOUT/index.html"><img src="https://github.com/AIGeeksGroup/SurgKit/raw/SCOUT/docs/SCOUT-cover.jpg" alt="SCOUT" width="100%"></a>
    </td>
    <td width="62%" valign="middle">
      <b>SCOUT: Task-Driven Robotic Ultrasound Scanning for Anatomical Target Localization</b>
      <br><br>
      Guohao Huo, Zeyu Zhang<sup>*</sup>, Jia Li, Hao Tang<sup>†</sup>
      <br>
      <sub><sup>*</sup>Project lead. <sup>†</sup>Corresponding author.</sub>
      <br><br>
      <b><a href="https://arxiv.org/abs/2612.25719">Paper</a> | <a href="https://github.com/AIGeeksGroup/SurgKit/tree/SCOUT">Code</a> | <a href="https://aigeeksgroup.github.io/SurgKit/SCOUT/index.html">Website</a> | <a href="https://huggingface.co/AIGeeksGroup/SCOUT">Models</a> | <a href="https://huggingface.co/datasets/AIGeeksGroup/SCOUT">Dataset</a></b>
    </td>
  </tr>
</table>


## Supported Frameworks

<table>
  <tr>
    <td align="center" width="25%" valign="top">
      <a href="https://github.com/NVIDIA-Medtech/GR00T-H"><img src="asset/frameworks/groot-h.jpg" alt="GR00T-H" width="100%"></a>
      <br><b><a href="https://github.com/NVIDIA-Medtech/GR00T-H">GR00T-H</a></b>
      <br><sub>Vision-language-action model for surgical robot control.</sub>
    </td>
    <td align="center" width="25%" valign="top">
      <a href="https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator"><img src="asset/frameworks/cosmos-h-surgical-simulator.jpg" alt="Cosmos-H-Surgical-Simulator" width="100%"></a>
      <br><b><a href="https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator">Cosmos-H-Surgical-Simulator</a></b>
      <br><sub>Generates surgical video from robot kinematic actions.</sub>
    </td>
    <td align="center" width="25%" valign="top">
      <a href="https://project-monai.github.io/"><img src="asset/frameworks/monai.jpg" alt="MONAI" width="100%"></a>
      <br><b><a href="https://project-monai.github.io/">MONAI</a></b>
      <br><sub>The PyTorch-based framework for medical-imaging AI.</sub>
    </td>
    <td align="center" width="25%" valign="top">
      <a href="https://biomni.stanford.edu/"><img src="asset/frameworks/biomni.jpg" alt="Biomni" width="100%"></a>
      <br><b><a href="https://biomni.stanford.edu/">Biomni</a></b>
      <br><sub>A general-purpose biomedical AI agent for biomedical research.</sub>
    </td>
  </tr>
</table>


## Supported Simulators

<table>
  <tr>
    <td align="center" width="25%" valign="top">
      <a href="https://orbit-surgical.github.io/"><img src="asset/simulators/orbit-surgical.jpg" alt="ORBIT-Surgical" width="100%"></a>
      <br><b><a href="https://orbit-surgical.github.io/">ORBIT-Surgical</a></b>
      <br><sub>Open simulation for learning surgical augmented dexterity.</sub>
    </td>
    <td align="center" width="25%" valign="top">
      <a href="https://sonogym.github.io/"><img src="asset/simulators/sonogym.jpg" alt="SonoGym" width="100%"></a>
      <br><b><a href="https://sonogym.github.io/">SonoGym</a></b>
      <br><sub>High-performance simulation for robotic ultrasound.</sub>
    </td>
    <td align="center" width="25%" valign="top">
      <a href="https://isaac-for-healthcare.github.io/"><img src="asset/simulators/isaac-for-healthcare.jpg" alt="Isaac for Healthcare" width="100%"></a>
      <br><b><a href="https://isaac-for-healthcare.github.io/">Isaac for Healthcare</a></b>
      <br><sub>Build, simulate and deploy healthcare robotics.</sub>
    </td>
    <td align="center" width="25%" valign="top">
      <a href="https://github.com/med-air/SurRoL"><img src="asset/simulators/surrol.jpg" alt="SurRoL" width="100%"></a>
      <br><b><a href="https://github.com/med-air/SurRoL">SurRoL</a></b>
      <br><sub>RL-centered, dVRK-compatible platform for surgical robot learning.</sub>
    </td>
  </tr>
</table>


## Why SurgKit

Running *one* model in *one* surgical simulator means reproducing somebody's
environment, learning their observation and action conventions, and writing an
evaluation loop. Doing it for a second simulator means starting over: the four
simulators above need four different Isaac Sim / PyBullet / Python stacks that
cannot be installed together, and each defines observations, actions, seeding
and "success" in its own way (two of them define no success at all).

SurgKit puts one small interface in front of all of them:

```python
import surgkit

env = surgkit.make("surrol/NeedlePick-v0")        # or "sonogym/…", "orbit-surgical/…", "i4h/…"
policy = surgkit.load("oracle")                   # or "groot-h", "random", your own class

report = surgkit.evaluate(env, policy, episodes=50)
print(report.summary())                           # success rate with a confidence interval, timing, …
```

- **One interface.** Every simulator is a `SurgEnv` with the same observation
  (`images` / `state` / `instruction`), action and episode conventions. Every
  framework plays one of four roles: `Policy` (GR00T-H), `WorldModel`
  (Cosmos-H), `Perception` (MONAI), `Agent` (Biomni).
- **No dependency conflicts.** Each backend stays in its own environment;
  SurgKit starts it as a worker process and passes arrays across. The core
  needs only NumPy. A simulator on Python 3.12, a model on Python 3.10 and
  your script can run together, on one machine or several.
- **Evaluation you can publish.** Shared seeds across policies, Wilson
  intervals, paired tests with multiple-comparison correction, resumable and
  shardable benchmark grids from a TOML file, and reference policies
  (`oracle`, `random`, `zero`) for every table.
- **The same stress tests everywhere.** Sensor noise, occlusion, action noise
  and delay are defined once and apply to any simulator.
- **Extensible.** A new simulator or model is one file and one registry entry;
  it can live in your own package.


## Installation

```bash
git clone -b toolkit https://github.com/AIGeeksGroup/SurgKit.git
cd SurgKit
pip install -e .            # needs only NumPy; Python 3.8+
surgkit doctor              # what is usable here, and how to enable the rest
```

Simulators and frameworks are installed separately, each in its own
environment, and SurgKit is told where they are. For example SurRoL:

```bash
git clone -b main https://github.com/med-air/SurRoL.git
python3.10 -m venv ~/envs/surrol && ~/envs/surrol/bin/pip install -U pip
~/envs/surrol/bin/pip install -e ./SurRoL "numpy<2"
export SURGKIT_SURROL_PYTHON=~/envs/surrol/bin/python
```

All backends: [docs/backends.md](docs/backends.md).


## Quick start

Without installing any simulator (a built-in toy task stands in):

```bash
surgkit list tasks                                  # 82 tasks across the simulators
surgkit run toy/PickLift-v0 --policy oracle --episodes 20
python examples/01_quickstart.py
```

With SurRoL:

```bash
surgkit run surrol/NeedlePick-v0 --policy oracle --episodes 20 --record runs/demo
surgkit bench configs/benchmarks/surrol_baselines.toml     # 10 tasks × 3 reference policies
surgkit summary runs/surrol-baselines
```

A perception model on a simulator camera, across three environments:

```python
env = surgkit.make("surrol/NeedlePick-v0")                       # PyBullet environment
segmenter = surgkit.load("monai", bundle="endoscopic_tool_segmentation")   # PyTorch environment
env = surgkit.wrappers.PerceptionOverlay(env, segmenter, camera="scene")
obs, _ = env.reset(seed=0)        # obs["images"] now also has "scene.mask"
```

More in [`examples/`](examples):

| Example | Shows |
|---|---|
| `01_quickstart.py` | the whole interface on a toy task |
| `02_surrol_evaluate.py` | two policies on the same SurRoL episodes, with a paired test |
| `03_perception_on_simulator.py` | SurRoL → MONAI, three environments in one script |
| `04_custom_policy.py` | your own policy under perturbations |
| `05_world_model_env.py` | rolling a policy out inside a world model |
| `06_groot_h_policy.py` | template for a GR00T-H checkpoint in a simulator |
| `07_add_a_simulator.py` | adding a simulator in one file |


## Status

| Backend | Role | Status |
|---|---|---|
| SurRoL | simulator | verified on a real installation, all 10 tasks |
| MONAI | perception | verified on a real installation (Model Zoo bundle) |
| ORBIT-Surgical | simulator | adapter written from source, tested against a stand-in |
| SonoGym | simulator | adapter written from source, tested against a stand-in |
| Isaac for Healthcare | simulator | adapter written from source, tested against a stand-in; experimental |
| GR00T-H | policy | adapter written from source, tested against a stand-in server speaking its protocol |
| Cosmos-H-Surgical-Simulator | world model | adapter written from source, tested against a stand-in |
| Biomni | agent | adapter written from source, tested against a stand-in |

"Tested against a stand-in" means the adapter has not yet been run against
the real backend. Details and caveats per backend are in
[docs/backends.md](docs/backends.md#verification-status).


## Documentation

- [docs/backends.md](docs/backends.md): installing each backend and telling SurgKit where it is
- [docs/architecture.md](docs/architecture.md): the interface, the process bridge and the reasons behind them
- [docs/evaluation.md](docs/evaluation.md): benchmarks, statistics and a reporting checklist

```bash
pip install -e ".[dev]" && pytest        # 152 tests; the 20 that need a real backend are skipped unless one is reachable
```
