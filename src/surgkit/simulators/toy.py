"""A dependency-free stand-in for a surgical simulator.

``toy/Reach-v0`` and ``toy/PickLift-v0`` move a point "tool tip" in a unit
workspace.  They exist so that tutorials, tests and the remote bridge can be
exercised on any machine in milliseconds, with the same observation and action
conventions as the real simulators (camera image, named state vectors,
delta-position + jaw actions, a scripted expert, a success flag).  They are
not models of surgery and must not be used to draw scientific conclusions.
"""

from __future__ import annotations

from typing import Any, List

import numpy as np

from ..errors import UnknownIdError
from ..types import ActionField, ActionSpec, ArraySpec, EnvSpec, make_obs
from .base import SimulatorBackend, SurgEnv, TaskInfo

_IMAGE = 96
_STEP = 0.05  # workspace units moved by an action of magnitude 1
_TOLERANCE = 0.05


class ToyEnv(SurgEnv):
    """A point tool tip that must reach a target, or pick an object and lift it."""

    def __init__(self, task: str, max_episode_steps: int = 60, image_size: int = _IMAGE) -> None:
        if task not in ("Reach-v0", "PickLift-v0"):
            raise UnknownIdError("the toy simulator has no task {!r}".format(task))
        self._pick = task == "PickLift-v0"
        self._size = int(image_size)
        self._max_steps = int(max_episode_steps)
        self._rng = np.random.default_rng()
        self._tip = np.zeros(3)
        self._object = np.zeros(3)
        self._goal = np.zeros(3)
        self._jaw = 1.0
        self._grasped = False
        self._t = 0
        instruction = (
            "grasp the object and lift it to the target" if self._pick else "move the tool tip to the target"
        )
        fields = (
            ActionField("delta_position", 0, 3, "tool-tip displacement, {} units per unit action".format(_STEP)),
            ActionField("jaw", 3, 4, "negative closes the jaw, positive opens it"),
        )
        self.spec = EnvSpec(
            id="toy/" + task,
            simulator="toy",
            task=task,
            robot="point tool",
            action=ActionSpec.box(4, -1.0, 1.0, fields, control="delta_ee_position+jaw"),
            images={"scene": ArraySpec((self._size, self._size, 3), "uint8", "top-down view")},
            state={
                "tip_position": ArraySpec((3,)),
                "jaw": ArraySpec((1,)),
                "object_position": ArraySpec((3,)),
                "goal_position": ArraySpec((3,)),
            },
            instruction=instruction,
            max_episode_steps=self._max_steps,
            control_hz=20.0,
            has_oracle=True,
        )

    # -- SurgEnv -----------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._tip = self._rng.uniform([0.2, 0.2, 0.5], [0.8, 0.8, 0.8])
        self._goal = self._rng.uniform([0.15, 0.15, 0.4], [0.85, 0.85, 0.7])
        if self._pick:
            self._object = self._rng.uniform([0.15, 0.15, 0.0], [0.85, 0.85, 0.0])
        else:
            self._object = self._goal.copy()
        self._jaw = 1.0
        self._grasped = False
        self._t = 0
        return self._obs(), {"success": False}

    def step(self, action):
        action = self.spec.action.clip(action)
        self._t += 1
        self._tip = np.clip(self._tip + _STEP * action[:3].astype(np.float64), 0.0, 1.0)
        self._jaw = 1.0 if action[3] >= 0 else -1.0
        if self._pick:
            near = np.linalg.norm(self._tip - self._object) < _TOLERANCE
            if self._jaw < 0 and near:
                self._grasped = True
            if self._jaw > 0:
                self._grasped = False
            if self._grasped:
                self._object = self._tip.copy()
            distance = float(np.linalg.norm(self._object - self._goal))
        else:
            distance = float(np.linalg.norm(self._tip - self._goal))
        success = distance < _TOLERANCE
        truncated = self._t >= self._max_steps and not success
        info = {"success": bool(success), "metrics": {"distance": distance}}
        return self._obs(), (0.0 if success else -1.0), bool(success), bool(truncated), info

    def render(self):
        return self._image()

    def oracle_action(self):
        action = np.zeros(4, dtype=np.float32)
        if self._pick and not self._grasped:
            target, jaw = self._object, 1.0
            if np.linalg.norm(self._tip - self._object) < 0.5 * _TOLERANCE:
                jaw = -1.0
        elif self._pick:
            target, jaw = self._goal, -1.0
        else:
            target, jaw = self._goal, 1.0
        action[:3] = np.clip((target - self._tip) / _STEP, -1.0, 1.0)
        action[3] = jaw
        return action

    # -- internals ---------------------------------------------------------

    def _obs(self):
        return make_obs(
            images={"scene": self._image()},
            state={
                "tip_position": self._tip,
                "jaw": [self._jaw],
                "object_position": self._object,
                "goal_position": self._goal,
            },
            instruction=self.spec.instruction,
        )

    def _image(self) -> np.ndarray:
        size = self._size
        image = np.full((size, size, 3), 235, dtype=np.uint8)
        self._dot(image, self._goal, (60, 170, 80), 5)
        if self._pick:
            self._dot(image, self._object, (200, 140, 40), 4)
        colour = (40, 60, 200) if self._jaw > 0 else (200, 40, 60)
        self._dot(image, self._tip, colour, 3)
        return image

    def _dot(self, image: np.ndarray, position: np.ndarray, colour, radius: int) -> None:
        size = self._size
        cx = int(round(position[0] * (size - 1)))
        cy = int(round((1.0 - position[1]) * (size - 1)))
        r = radius + int(round(2 * position[2]))  # higher points are drawn larger
        y0, y1 = max(cy - r, 0), min(cy + r + 1, size)
        x0, x1 = max(cx - r, 0), min(cx + r + 1, size)
        if y0 >= y1 or x0 >= x1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        image[y0:y1, x0:x1][mask] = colour


class ToyBackend(SimulatorBackend):
    name = "toy"

    def tasks(self) -> List[TaskInfo]:
        return [
            TaskInfo("Reach-v0", "point tool", "move the tool tip to a target", True, True),
            TaskInfo("PickLift-v0", "point tool", "grasp an object and lift it to a target", True, True),
        ]

    def make(self, task: str, **kwargs: Any) -> SurgEnv:
        return ToyEnv(task, **kwargs)
