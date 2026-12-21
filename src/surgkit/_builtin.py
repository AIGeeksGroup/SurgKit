"""Registry entries of the simulators and frameworks that ship with SurgKit."""

from __future__ import annotations

from .registry import FrameworkEntry, SimulatorEntry, register_framework, register_simulator

_DOCS = "docs/backends.md"

SIMULATORS = [
    SimulatorEntry(
        name="surrol",
        title="SurRoL",
        summary="RL-centered, dVRK-compatible platform for surgical robot learning (PyBullet).",
        entry_point="surgkit.simulators.surrol:SurRoLBackend",
        requires=("surrol", "gym", "pybullet"),
        homepage="https://github.com/med-air/SurRoL",
        install="clone the `main` branch and `pip install -e .`; see {}#surrol".format(_DOCS),
    ),
    SimulatorEntry(
        name="orbit-surgical",
        title="ORBIT-Surgical",
        summary="Open simulation for learning surgical augmented dexterity (Isaac Lab 1.x).",
        entry_point="surgkit.simulators.orbit_surgical:OrbitSurgicalBackend",
        requires=("omni.isaac.lab|isaaclab", "orbit.surgical.tasks"),
        homepage="https://orbit-surgical.github.io/",
        install="Isaac Sim 4.1 + Isaac Lab 1.x + ./orbitsurgical.sh; see {}#orbit-surgical".format(_DOCS),
    ),
    SimulatorEntry(
        name="sonogym",
        title="SonoGym",
        summary="High-performance simulation for robotic ultrasound (Isaac Lab 2.1).",
        entry_point="surgkit.simulators.sonogym:SonoGymBackend",
        requires=("isaaclab", "spinal_surgery"),
        homepage="https://sonogym.github.io/",
        install="Isaac Sim 4.5 + Isaac Lab 2.1 + assets from Hugging Face; see {}#sonogym".format(_DOCS),
    ),
    SimulatorEntry(
        name="i4h",
        title="Isaac for Healthcare",
        summary="Build, simulate and deploy healthcare robotics (Isaac Lab 3.0 + Arena).",
        entry_point="surgkit.simulators.i4h:I4HBackend",
        requires=("isaaclab", "i4h_arena"),
        homepage="https://isaac-for-healthcare.github.io/",
        install="i4h-workflows ./setup.sh (Isaac Sim 6.2, Python 3.12); see {}#isaac-for-healthcare".format(_DOCS),
    ),
    SimulatorEntry(
        name="toy",
        title="Toy tasks",
        summary="Dependency-free stand-in tasks for tutorials and tests; not a model of surgery.",
        entry_point="surgkit.simulators.toy:ToyBackend",
    ),
]

FRAMEWORKS = [
    FrameworkEntry(
        name="groot-h",
        title="GR00T-H",
        summary="Vision-language-action model for surgical robot control.",
        role="policy",
        entry_point="surgkit.frameworks.groot_h:GrootHPolicy",
        # Either the model itself or the two packages its server protocol needs.
        requires=("gr00t|zmq", "gr00t|msgpack"),
        homepage="https://github.com/NVIDIA-Medtech/GR00T-H",
        install="`uv sync --python 3.10` in the GR00T-H repo; see {}#gr00t-h".format(_DOCS),
    ),
    FrameworkEntry(
        name="cosmos-h",
        title="Cosmos-H-Surgical-Simulator",
        summary="Generates surgical video from robot kinematic actions.",
        role="world_model",
        entry_point="surgkit.frameworks.cosmos_h:CosmosHSimulator",
        requires=("cosmos_predict2", "torch"),
        homepage="https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator",
        install="`uv sync --extra=cu128` in the repo; see {}#cosmos-h-surgical-simulator".format(_DOCS),
    ),
    FrameworkEntry(
        name="monai",
        title="MONAI",
        summary="The PyTorch-based framework for medical-imaging AI.",
        role="perception",
        entry_point="surgkit.frameworks.monai:MonaiBundle",
        requires=("monai", "torch"),
        homepage="https://project-monai.github.io/",
        install="pip install surgkit[monai]",
    ),
    FrameworkEntry(
        name="biomni",
        title="Biomni",
        summary="A general-purpose biomedical AI agent for biomedical research.",
        role="agent",
        entry_point="surgkit.frameworks.biomni:BiomniAgent",
        requires=("biomni",),
        homepage="https://biomni.stanford.edu/",
        install="pip install biomni (in its own environment or container); see {}#biomni".format(_DOCS),
    ),
    FrameworkEntry(
        name="random",
        title="Random policy",
        summary="Baseline: uniform random actions.",
        role="policy",
        entry_point="surgkit.frameworks.baselines:RandomPolicy",
    ),
    FrameworkEntry(
        name="zero",
        title="Zero policy",
        summary="Baseline: the zero action at every step.",
        role="policy",
        entry_point="surgkit.frameworks.baselines:ZeroPolicy",
    ),
    FrameworkEntry(
        name="oracle",
        title="Scripted expert",
        summary="Reference: the simulator's own scripted expert.",
        role="policy",
        entry_point="surgkit.frameworks.baselines:OraclePolicy",
    ),
]


def register_builtins() -> None:
    for entry in SIMULATORS:
        register_simulator(entry, replace=True)
    for entry in FRAMEWORKS:
        register_framework(entry, replace=True)
