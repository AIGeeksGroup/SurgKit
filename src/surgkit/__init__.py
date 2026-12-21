"""SurgKit: one interface to surgical-robot simulators and foundation-model frameworks.

>>> import surgkit
>>> env = surgkit.make("surrol/NeedlePick-v0")       # any simulator, same interface
>>> policy = surgkit.load("oracle")                  # any framework, same interface
>>> report = surgkit.evaluate(env, policy, episodes=20)
>>> report.summary()["success_rate"]

See ``README.md`` for a tour and ``docs/`` for the details.
"""

from . import data, models, open_h, wrappers
from ._builtin import register_builtins
from .api import list_frameworks, list_models, list_simulators, list_tasks, load, make
from .errors import BackendNotAvailable, RemoteError, SurgKitError, UnknownIdError
from .eval import EpisodeResult, EvalReport, Recorder, evaluate, evaluate_open_loop, rollout
from .frameworks.base import (
    Agent,
    AgentResult,
    Answer,
    Framework,
    Perception,
    Policy,
    Reasoner,
    WorldModel,
)
from .registry import (
    FrameworkEntry,
    SimulatorEntry,
    register_framework,
    register_simulator,
)
from .simulators.base import SimulatorBackend, SurgEnv, TaskInfo, Wrapper
from .types import (
    ActionField,
    ActionSpec,
    ArraySpec,
    EnvSpec,
    Observation,
    check_obs,
    make_obs,
    spec_from_obs,
)
from .world_env import WorldModelEnv

__version__ = "0.1.0"

register_builtins()

__all__ = [
    "ActionField",
    "ActionSpec",
    "Agent",
    "AgentResult",
    "Answer",
    "ArraySpec",
    "BackendNotAvailable",
    "EnvSpec",
    "EpisodeResult",
    "EvalReport",
    "Framework",
    "FrameworkEntry",
    "Observation",
    "Perception",
    "Policy",
    "Reasoner",
    "Recorder",
    "RemoteError",
    "SimulatorBackend",
    "SimulatorEntry",
    "SurgEnv",
    "SurgKitError",
    "TaskInfo",
    "UnknownIdError",
    "WorldModel",
    "WorldModelEnv",
    "Wrapper",
    "__version__",
    "check_obs",
    "data",
    "evaluate",
    "evaluate_open_loop",
    "list_frameworks",
    "list_models",
    "list_simulators",
    "list_tasks",
    "load",
    "make",
    "models",
    "open_h",
    "register_framework",
    "register_simulator",
    "rollout",
    "spec_from_obs",
    "wrappers",
]
