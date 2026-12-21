<p align="center"><img src="asset/surgkit.gif" alt="SurgKit" width="100%"></p>

<h1 align="center">SurgKit: A Toolbox for Surgical Robotics</h1>

<p align="center">
  <b><a href="docs/quickstart.md">Quick start</a> | <a href="docs/simulation.md">Simulation</a> | <a href="docs/dataset.md">Datasets</a> | <a href="docs/foundation_models.md">Foundation models</a> | <a href="docs/vision_tools.md">Vision tools</a> | <a href="docs/agent_tools.md">Agent tools</a> | <a href="docs/evaluation.md">Evaluation</a> | <a href="docs/architecture.md">Architecture</a></b>
</p>

SurgKit puts one small interface in front of the simulators, datasets,
foundation models, vision models and agents of surgical robotics. Each of them
keeps its own environment; SurgKit talks to it as a worker process, so nothing
conflicts and the core needs only NumPy.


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
      <a href="https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator"><img src="asset/frameworks/cosmos-h-surgical-simulator.jpg" alt="Cosmos-H" width="100%"></a>
      <br><b><a href="https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator">Cosmos-H</a></b>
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
  <tr>
    <td align="center" width="25%" valign="top">
      <a href="https://pi.dev"><img src="asset/frameworks/pi.jpg" alt="Pi" width="100%"></a>
      <br><b><a href="https://pi.dev">Pi</a></b>
      <br><sub>A minimal, extensible agent harness that you can make your own.</sub>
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


## Quick start

**[docs/quickstart.md](docs/quickstart.md)**: installation, one environment
per backend, telling SurgKit where each backend is, model weights, a first
real simulator, and running the tests.

```bash
git clone https://github.com/AIGeeksGroup/SurgKit.git && cd SurgKit
pip install -e .                                            # needs only NumPy; Python 3.8+
surgkit doctor                                              # what is usable here
surgkit run toy/PickLift-v0 --policy oracle --episodes 20   # works without any simulator
```

```python
import surgkit

env = surgkit.make("surrol/NeedlePick-v0")        # any simulator
policy = surgkit.load("oracle")                   # any model, by name or Hugging Face id
print(surgkit.evaluate(env, policy, episodes=50).summary())
```

Every simulator and model below is labelled *verified* (run for real),
*adapter* (written, not yet run on the real thing) or *catalogued* (listed,
no adapter yet).


## Simulation

**[docs/simulation.md](docs/simulation.md)**: installing each simulator, its
tasks, how success is defined, stress tests (sensor noise, occlusion, action
noise and delay) that work in all of them, and adding a simulator.

| Simulator | Tasks | Status |
|---|---|---|
| SurRoL | 10 | verified on a real installation |
| ORBIT-Surgical | 54 | adapter |
| SonoGym | 3 | adapter |
| Isaac for Healthcare | 13 | adapter, experimental |


## Datasets

**[docs/dataset.md](docs/dataset.md)**: browsing and partially downloading
Open-H, what its sub-datasets look like inside, LeRobot datasets, recording
your own, and open-loop evaluation against recorded actions.

| Dataset | Content | Status |
|---|---|---|
| [Open-H-Embodiment](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment) | 165 sub-datasets, 123,397 episodes, 774 hours of surgical, ultrasound and endoscopy robot data | verified on samples of four sub-datasets |
| Any LeRobot v2.x dataset | a local folder in LeRobot format (v3 is not read yet) | same reader as Open-H |
| Your own recordings | episodes of any policy in any supported simulator | tested on the built-in toy tasks |

```bash
surgkit open-h list --robot dvrk
surgkit open-h download Surgical/hamlyn/tissue_lifting --dest data/open-h --episodes 2
surgkit openloop Surgical/hamlyn/tissue_lifting --open-h data/open-h --policy zero --policy mean-action
```


## Foundation models

**[docs/foundation_models.md](docs/foundation_models.md)**: what each model
does and needs, how to connect it to a simulator or a dataset, and what such
an experiment does and does not show.

| Model | Role | Status |
|---|---|---|
| GR00T-H N1.7 | policy | **verified** on the released weights, open loop on Open-H |
| GR00T-H (N1.6) | policy | adapter (non-commercial weights) |
| Cosmos-H-Surgical-Simulator | world model | adapter |
| Cosmos-H-Dreams, Cosmos3-H-Dreams, Cosmos3-H-Embodied-Nano, Cosmos-H-Surgical | world models, video | catalogued |


## Vision tools

**[docs/vision_tools.md](docs/vision_tools.md)**: every model with its
licence, environment, usage, measured cost, and caveats.

### NVIDIA models

From the [NVIDIA medtech open models](https://huggingface.co/collections/nvidia/medtech-open-models), loaded by Hugging Face id.

| Model | Does | Status |
|---|---|---|
| NV-Segment-CT | segments 132 structures in CT, by name or by click | **verified** on the released weights |
| NV-Reason-CT | answers questions about a CT scan and writes reports | **verified** on the released weights |
| Cosmos-Tokenizer-Surg | turns surgical video frames into tokens and back | **verified** on the released weights |
| NV-Segment-CTMR, NV-Reason-CXR-3B | CT/MR segmentation, chest X-ray reasoning | adapter (non-commercial weights) |
| NV-Generate-CT / -MR / -MR-Brain, NV-Raw2insights-MRI, NV-Raw2Insights-US | image generation, raw-signal reconstruction | catalogued |

```python
seg = surgkit.load("nvidia/NV-Segment-CT")
mask = seg.predict("scan.nii.gz", labels=["spleen", "liver"])["mask"]

ct = surgkit.load("nvidia/NV-Reason-CT")
print(ct.ask("scan.nii.gz", "Write a structured abdominal CT report.", region="abdomen").text)
```

### MONAI models

| Model | Does | Status |
|---|---|---|
| Any MONAI Model Zoo bundle | segmentation and other tasks on 2-D camera frames and 3-D volumes | **verified** with two bundles (`endoscopic_tool_segmentation`, `spleen_ct_segmentation`) |

```python
tools = surgkit.load("monai", bundle="endoscopic_tool_segmentation")
mask = tools.predict(frame)["mask"]               # frame: uint8 (H, W, 3)
```


## Agent tools

**[docs/agent_tools.md](docs/agent_tools.md)**: setup, the SurgKit skill,
safety (agents execute model-written commands), and what an agent's answer
is worth.

| Agent | What it is | Status |
|---|---|---|
| [pi](https://github.com/earendil-works/pi) | open-source agent harness; ships here with a SurgKit skill so it can run simulators, models and evaluations for you | verified against the real program with a scripted model |
| [Biomni](https://biomni.stanford.edu/) | general-purpose biomedical research agent | adapter |

```bash
surgkit agent pi "Compare the oracle and random policies on toy/PickLift-v0 over 50 episodes."
```


## More documentation

- [docs/evaluation.md](docs/evaluation.md): benchmarks, statistics and a reporting checklist
- [docs/architecture.md](docs/architecture.md): the interface, the process bridge, and how to add a simulator or model
- [examples/](examples): runnable scripts, from a toy task to a world-model rollout
