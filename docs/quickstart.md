# Quick start

This page takes you from nothing to a first result, and explains the one idea
you need for everything else: **each backend lives in its own environment, and
SurgKit is told where it is.**

- [Install SurgKit](#install-surgkit)
- [First run, without any backend](#first-run-without-any-backend)
- [Environments: one per backend](#environments-one-per-backend)
- [Telling SurgKit where a backend is](#telling-surgkit-where-a-backend-is)
- [Model weights](#model-weights)
- [A first real simulator](#a-first-real-simulator)
- [Where next](#where-next)
- [Running the tests](#running-the-tests)

## Install SurgKit

```bash
git clone https://github.com/AIGeeksGroup/SurgKit.git
cd SurgKit
pip install -e .            # Python 3.8+; the only dependency is NumPy
surgkit doctor              # what is usable here, and how to enable the rest
```

Optional extras, all small:

| Extra | Adds | Needed for |
|---|---|---|
| `pip install -e ".[data]"` | pyarrow, pillow, imageio, huggingface_hub | reading LeRobot / Open-H datasets, downloading models |
| `pip install -e ".[video]"` | imageio + ffmpeg | saving rollout videos |
| `pip install -e ".[dev]"` | pytest, ruff | running the tests |

The core is deliberately this light because it is also imported *inside* each
backend's environment, some of which run old Python versions.

## First run, without any backend

A built-in toy task stands in for a simulator, so the whole interface can be
tried immediately:

```bash
surgkit list tasks                                         # every task of every simulator
surgkit run toy/PickLift-v0 --policy oracle --episodes 20  # success rate with a confidence interval
python examples/01_quickstart.py
```

The same thing in Python:

```python
import surgkit

env = surgkit.make("toy/PickLift-v0")       # later: "surrol/NeedlePick-v0", "sonogym/...", ...
policy = surgkit.load("oracle")             # later: "groot-h", or your own class

report = surgkit.evaluate(env, policy, episodes=20)
print(report.summary())
```

`surgkit.make` returns an environment and `surgkit.load` a model. Those two
calls, and the objects they return, are the whole interface; the rest of the
documentation is about what you can put inside the quotes.

## Environments: one per backend

The simulators and models SurgKit integrates cannot be installed together.
They pin different versions of Python, PyTorch, Isaac Sim and transformers:

| Backend | Python | What it pins |
|---|---|---|
| SurRoL | 3.10 | PyBullet, classic `gym`, NumPy < 2 |
| ORBIT-Surgical | 3.10 | Isaac Sim 4.1, Isaac Lab 1.x |
| SonoGym | 3.10 | Isaac Sim 4.5, Isaac Lab 2.1 |
| Isaac for Healthcare | 3.12 | Isaac Sim 6.2, Isaac Lab 3.0 + Arena |
| GR00T-H | 3.10 | PyTorch 2.7, flash-attn |
| Cosmos-H-Surgical-Simulator | 3.10+ | Cosmos-Predict2.5, CUDA 12.8 wheels |
| NV-Segment (VISTA3D) | 3.11 | MONAI 1.5, **transformers 4.x** |
| NV-Reason-CT | 3.11 | MONAI 1.5+, **transformers 5.6** |
| Cosmos-Tokenizer-Surg | any | ONNX Runtime |
| MONAI bundles | 3.10+ | MONAI, PyTorch |
| Biomni | 3.11+ | LangChain stack, a language-model API |
| pi | Node.js 22.19+ | a language-model provider |

So you do not try. You install each backend **in its own environment,
following its own instructions**, and SurgKit starts it as a worker process
and passes arrays back and forth. Your script, a simulator on Python 3.12 and
a model on Python 3.10 run together, on one machine or several, and none of
them knows about the others' dependencies.

The backend's environment does not even need SurgKit installed: SurgKit puts
itself on the worker's path.

Per-backend installation is in the page for its kind:
[simulation](simulation.md), [foundation models](foundation_models.md),
[vision tools](vision_tools.md), [agent tools](agent_tools.md).

## Telling SurgKit where a backend is

For every backend SurgKit looks, in this order, at:

1. arguments to the call: `surgkit.make(id, python="...")` or `address="host:port"`;
2. environment variables `SURGKIT_<NAME>_PYTHON` / `SURGKIT_<NAME>_ADDRESS`,
   where `<NAME>` is the backend name in capitals with `-` written `_`
   (`orbit-surgical` → `SURGKIT_ORBIT_SURGICAL_PYTHON`);
3. the config file `~/.config/surgkit/config.toml` (or the file named by
   `$SURGKIT_CONFIG`); a complete sample is
   [`configs/config.example.toml`](../configs/config.example.toml);
4. otherwise the backend is expected in the current environment.

`python` means "start a worker with this interpreter":

```toml
# ~/.config/surgkit/config.toml
[simulators.surrol]
python = "~/envs/surrol/bin/python"

[frameworks.nv-segment]
python = "~/envs/nv-segment/bin/python"

[models]
root = "/data/models"          # where checkpoints are kept
```

`address` means "a server is already running there". Start one with
`surgkit serve` inside the backend's environment, on another machine if you
like:

```bash
# on the GPU node, inside the simulator's environment
surgkit serve --kind simulator --id surrol/NeedlePick-v0 --host 0.0.0.0 --port 7000
# on your laptop
SURGKIT_SURROL_ADDRESS=gpu-node:7000 surgkit run surrol/NeedlePick-v0
```

The server is unauthenticated unless `SURGKIT_WORKER_TOKEN` is set on both
sides; bind it to a trusted network only.

Two commands tell you where you stand:

```bash
surgkit doctor                       # every backend: usable here, in a worker, or what is missing
surgkit info surrol/NeedlePick-v0    # start the environment and print its observation/action layout
```

## Model weights

Released checkpoints are kept in one directory, one sub-directory per model:
`$SURGKIT_MODELS`, else `[models] root` in the config file, else
`~/.cache/surgkit/models`.

```bash
surgkit list models                      # every catalogued model: licence, size, level of support
surgkit model nvidia/NV-Segment-CT       # details of one
surgkit download nvidia/NV-Segment-CT    # prints the licence, then fetches the files
```

Downloading is your agreement to the model's licence, not SurgKit's. Several
models are released for non-commercial use only; the `commercial` column says
which.

## A first real simulator

SurRoL is the lightest of the four (PyBullet, no GPU needed):

```bash
git clone -b main https://github.com/med-air/SurRoL.git
python3.10 -m venv ~/envs/surrol && ~/envs/surrol/bin/pip install -U pip
~/envs/surrol/bin/pip install -e ./SurRoL "numpy<2"
export SURGKIT_SURROL_PYTHON=~/envs/surrol/bin/python

surgkit run surrol/NeedlePick-v0 --policy oracle --episodes 20 --record runs/demo
surgkit bench configs/benchmarks/surrol_baselines.toml     # 10 tasks x 3 reference policies
surgkit summary runs/surrol-baselines
```

And a first model on its camera, across three environments in one script:

```python
env = surgkit.make("surrol/NeedlePick-v0")                                  # PyBullet environment
segmenter = surgkit.load("monai", bundle="endoscopic_tool_segmentation")    # PyTorch environment
env = surgkit.wrappers.PerceptionOverlay(env, segmenter, camera="scene")
obs, _ = env.reset(seed=0)        # obs["images"] now also has "scene.mask"
```

## Where next

| You want to | Read |
|---|---|
| run tasks in a simulator | [simulation.md](simulation.md) |
| use Open-H, LeRobot data, or record your own | [dataset.md](dataset.md) |
| run GR00T-H or a Cosmos-H world model | [foundation_models.md](foundation_models.md) |
| segment, describe or tokenize medical images | [vision_tools.md](vision_tools.md) |
| let an agent run experiments for you | [agent_tools.md](agent_tools.md) |
| design a benchmark and report it properly | [evaluation.md](evaluation.md) |
| add a simulator or model, or understand the design | [architecture.md](architecture.md) |

Worked examples are in [`examples/`](../examples):

| Example | Shows |
|---|---|
| `01_quickstart.py` | the whole interface on a toy task |
| `02_surrol_evaluate.py` | two policies on the same SurRoL episodes, with a paired test |
| `03_perception_on_simulator.py` | SurRoL → MONAI, three environments in one script |
| `04_custom_policy.py` | your own policy under perturbations |
| `05_world_model_env.py` | rolling a policy out inside a world model |
| `06_groot_h_policy.py` | template for a GR00T-H checkpoint in a simulator |
| `07_add_a_simulator.py` | adding a simulator in one file |

## Running the tests

```bash
pip install -e ".[dev]" && pytest
```

The default run needs nothing but NumPy; tests that need a real backend are
skipped unless SurgKit can reach it. To include them, point SurgKit at the
backends and at some test data, then run `pytest` again:

```bash
export SURGKIT_SURROL_PYTHON=~/envs/surrol/bin/python
export SURGKIT_MONAI_PYTHON=~/envs/monai/bin/python
export SURGKIT_NV_SEGMENT_PYTHON=~/envs/nv-segment/bin/python
export SURGKIT_NV_REASON_PYTHON=~/envs/nv-reason/bin/python
export SURGKIT_COSMOS_TOKENIZER_PYTHON=~/envs/onnx/bin/python
export SURGKIT_PI_BIN=$(command -v pi)
export SURGKIT_MODELS=/data/models
export SURGKIT_TEST_CT=/data/Task09_Spleen/imagesTr/spleen_10.nii.gz          # an abdominal CT
export SURGKIT_TEST_CT_SPLEEN=/data/Task09_Spleen/labelsTr/spleen_10.nii.gz   # its spleen mask
export SURGKIT_TEST_FRAME=/data/frame.png                                     # a surgical video frame
export SURGKIT_TEST_OPEN_H_DIR=/data/open-h                                   # a partial Open-H download
```
