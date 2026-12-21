"""The environment interface every simulator adapter implements."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..types import EnvSpec, Observation

StepResult = Tuple[Observation, float, bool, bool, Dict[str, Any]]


class SurgEnv(abc.ABC):
    """One simulated task, with the Gymnasium calling convention.

    ``reset`` returns ``(obs, info)`` and ``step`` returns
    ``(obs, reward, terminated, truncated, info)``.  Observations and actions
    use the formats in :mod:`surgkit.types`.  Two conventions are specific to
    SurgKit:

    * ``info["success"]`` is a ``bool`` whenever the simulator can tell whether
      the task has been achieved.  If the key is absent, success is unknown.
    * an environment holds a single instance of the task.  Parallelism comes
      from running several environments in separate processes.
    """

    spec: EnvSpec

    @abc.abstractmethod
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Observation, Dict[str, Any]]:
        """Start a new episode."""

    @abc.abstractmethod
    def step(self, action: Any) -> StepResult:
        """Apply one action of shape ``(spec.action.dim,)``."""

    def render(self) -> Optional[np.ndarray]:
        """An RGB frame of the scene for a person to look at, or ``None``."""
        return None

    def oracle_action(self) -> np.ndarray:
        """The simulator's scripted expert action for the current state.

        Only environments with ``spec.has_oracle`` implement this.
        """
        raise NotImplementedError("{} has no scripted expert".format(self.spec.id))

    def close(self) -> None:
        """Release the simulator.  Safe to call more than once."""

    @property
    def unwrapped(self) -> "SurgEnv":
        return self

    def __enter__(self) -> "SurgEnv":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return "<{} {}>".format(type(self).__name__, getattr(self, "spec", None) and self.spec.id)


class Wrapper(SurgEnv):
    """Base class for environments that modify another environment."""

    def __init__(self, env: SurgEnv) -> None:
        self.env = env

    @property
    def spec(self) -> EnvSpec:  # type: ignore[override]
        return self.env.spec

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        return self.env.step(action)

    def render(self):
        return self.env.render()

    def oracle_action(self):
        return self.env.oracle_action()

    def close(self):
        self.env.close()

    @property
    def unwrapped(self) -> SurgEnv:
        return self.env.unwrapped

    def __repr__(self) -> str:
        return "<{}{!r}>".format(type(self).__name__, self.env)


@dataclass(frozen=True)
class TaskInfo:
    """One line of a simulator's task catalogue."""

    id: str
    robot: str = ""
    description: str = ""
    cameras: bool = False
    oracle: bool = False


class SimulatorBackend(abc.ABC):
    """Creates environments of one simulator.

    A backend module must be importable without the simulator installed: the
    simulator's own packages are imported inside :meth:`make`, not at module
    level.  That is what lets ``surgkit list`` and ``surgkit doctor`` describe
    backends that live in other environments.
    """

    #: Registry name, the part before the slash in an environment id.
    name: str = ""

    @abc.abstractmethod
    def tasks(self) -> List[TaskInfo]:
        """The tasks this adapter knows about.

        The list is a static catalogue taken from the simulator's source.  A
        task that is missing from it can still be created by id.
        """

    @abc.abstractmethod
    def make(self, task: str, **kwargs: Any) -> SurgEnv:
        """Create the environment for ``task`` in this process."""
