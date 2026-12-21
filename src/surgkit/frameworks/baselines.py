"""Reference policies that need no model.

They bound what a learned policy can score: ``random`` and ``zero`` from
below, ``oracle`` (the simulator's own scripted expert) from above.  Every
benchmark table should include them.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from ..errors import SurgKitError
from ..types import Observation
from .base import Policy


class RandomPolicy(Policy):
    """Samples each action independently from the action bounds."""

    def __init__(self, seed: Optional[int] = 0) -> None:
        self._seed = seed
        self._episode = 0
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        # A fresh, reproducible stream per episode: episode k of two runs with
        # the same seed sees the same actions, whatever happened before it.
        if self._seed is None:
            self._rng = np.random.default_rng()
        else:
            self._rng = np.random.default_rng([self._seed, self._episode])
        self._episode += 1

    def act(self, obs: Observation) -> np.ndarray:
        if self.spec is None:
            raise SurgKitError("RandomPolicy must be bound to an environment before act()")
        return self.spec.action.sample(self._rng)


class ZeroPolicy(Policy):
    """Always returns the zero action (for delta controllers: hold still)."""

    def act(self, obs: Observation) -> np.ndarray:
        if self.spec is None:
            raise SurgKitError("ZeroPolicy must be bound to an environment before act()")
        return self.spec.action.zeros()


class OraclePolicy(Policy):
    """Plays the simulator's scripted expert.

    The expert reads the simulator's internal state, so this policy only works
    with the environment it is bound to and ignores the observation.
    """

    def __init__(self) -> None:
        self._env = None

    def bind(self, env: Any) -> None:
        if not env.spec.has_oracle:
            raise SurgKitError("{} has no scripted expert".format(env.spec.id))
        self._env = env
        self.spec = env.spec

    def bind_spec(self, spec: Any) -> None:
        raise SurgKitError(
            "the oracle policy needs the environment itself, not only its spec; "
            "it cannot run in a different process from the environment's proxy"
        )

    def act(self, obs: Observation) -> np.ndarray:
        if self._env is None:
            raise SurgKitError("OraclePolicy must be bound to an environment before act()")
        return np.asarray(self._env.oracle_action(), dtype=np.float32)


class FunctionPolicy(Policy):
    """Wraps ``fn(obs) -> action`` (or action chunk) as a policy."""

    def __init__(self, fn: Callable[[Observation], Any], reset: Optional[Callable[[], None]] = None) -> None:
        self._fn = fn
        self._reset = reset

    def reset(self) -> None:
        if self._reset is not None:
            self._reset()

    def act(self, obs: Observation) -> np.ndarray:
        return np.asarray(self._fn(obs), dtype=np.float32)
