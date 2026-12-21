"""Use a world model as if it were a simulator.

:class:`WorldModelEnv` turns any :class:`~surgkit.frameworks.base.WorldModel`
(for example Cosmos-H-Surgical-Simulator) into a :class:`SurgEnv` whose camera
images are generated video.  A policy can then be rolled out "in imagination",
and the same policy, seeds and evaluation code can be pointed at a physics
simulator for comparison.

Two properties follow from how action-conditioned video models work, and the
class does not hide them:

* The model generates a block of frames from a block of actions
  (``actions_per_call``).  Inside a block the environment has nothing new to
  show, so it returns the last generated frame and sets ``info["stale"]``;
  the observation refreshes when the block is complete.  Use policies that
  act in chunks of that size.
* A video has no notion of task success.  ``info["success"]`` is reported only
  if you supply a ``judge`` (a function of the generated frames, e.g. built on
  a perception model); otherwise success is unknown.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from .frameworks.base import WorldModel
from .simulators.base import SurgEnv
from .types import ActionSpec, ArraySpec, EnvSpec, make_obs, to_uint8_image

FrameSource = Union[np.ndarray, Callable[[Optional[int]], np.ndarray]]
Judge = Callable[[List[np.ndarray]], Optional[bool]]


class WorldModelEnv(SurgEnv):
    """A :class:`SurgEnv` backed by a world model.

    Parameters
    ----------
    model:
        The world model.
    initial_frame:
        The first camera frame of every episode, or ``fn(seed) -> frame`` to
        draw one per episode (for example from a dataset of real frames).
    action:
        Layout of the actions the model is conditioned on.
    max_episode_steps:
        Episode length in actions.
    judge:
        ``fn(frames) -> Optional[bool]``, called on all frames generated so far
        whenever a block completes.
    """

    def __init__(
        self,
        model: WorldModel,
        initial_frame: FrameSource,
        action: ActionSpec,
        *,
        max_episode_steps: int = 48,
        camera: str = "camera",
        instruction: str = "",
        judge: Optional[Judge] = None,
        name: str = "world-model",
    ) -> None:
        self._model = model
        self._initial = initial_frame
        self._judge = judge
        self._camera = camera
        self._block = int(model.actions_per_call or 1)
        self._frames: List[np.ndarray] = []
        self._pending: List[np.ndarray] = []
        self._seed: Optional[int] = None
        self._calls = 0
        self._t = 0
        self._success: Optional[bool] = None
        self._max_steps = int(max_episode_steps)
        first = self._first_frame(None)
        self.spec = EnvSpec(
            id="world-model/" + name,
            simulator="world-model",
            task=name,
            action=action,
            images={camera: ArraySpec(tuple(first.shape), "uint8", "generated video")},
            instruction=instruction,
            max_episode_steps=self._max_steps,
            extras={"actions_per_call": self._block},
        )

    def _first_frame(self, seed: Optional[int]) -> np.ndarray:
        frame = self._initial(seed) if callable(self._initial) else self._initial
        return to_uint8_image(frame)

    def _obs(self):
        return make_obs(images={self._camera: self._frames[-1]}, instruction=self.spec.instruction)

    def reset(self, *, seed=None, options=None):
        self._seed = seed
        self._frames = [self._first_frame(seed)]
        self._pending = []
        self._calls = 0
        self._t = 0
        self._success = None
        return self._obs(), {}

    def step(self, action):
        if not self._frames:
            raise RuntimeError("call reset() before step()")
        self._pending.append(self.spec.action.validate(action))
        self._t += 1
        info: Dict[str, Any] = {"stale": True}
        if len(self._pending) == self._block:
            seed = None if self._seed is None else self._seed + self._calls
            generated = self._model.generate(
                np.stack(self._frames[-1:]),
                np.stack(self._pending),
                prompt=self.spec.instruction or None,
                seed=seed,
            )
            self._frames.extend(to_uint8_image(frame) for frame in generated)
            self._pending = []
            self._calls += 1
            info["stale"] = False
            if self._judge is not None:
                self._success = self._judge(list(self._frames))
        if self._success is not None:
            info["success"] = bool(self._success)
        truncated = self._t >= self._max_steps
        return self._obs(), 0.0, False, truncated, info

    def render(self):
        return self._frames[-1] if self._frames else None

    @property
    def frames(self) -> Sequence[np.ndarray]:
        """Every frame of the current episode: the initial one, then the generated ones."""
        return list(self._frames)
