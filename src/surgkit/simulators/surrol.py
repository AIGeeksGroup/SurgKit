"""Adapter for SurRoL (PyBullet, dVRK), https://github.com/med-air/SurRoL.

Written against the ``main`` branch (the original IROS 2021 release, which is
the one that installs as the ``surrol`` package with the ten classic tasks).
The repository's default branch holds a later project with several diverging
copies of the package; install ``main`` unless you know you need another.

What the adapter changes relative to using SurRoL through ``gym.make``:

* it instantiates the task class directly, so it works with any ``gym``
  version from 0.15 to 0.26 (SurRoL's old ``reset``/``step`` signatures break
  under the wrappers that newer ``gym.make`` adds);
* SurRoL has no camera observations; the adapter renders the scene camera
  (640x480) into ``images["scene"]`` unless ``images=False``;
* SurRoL draws its random scenes from NumPy's *global* generator and ignores
  ``seed``; the adapter seeds that generator at ``reset(seed=...)``, which
  makes episodes reproducible and, as a side effect, reseeds ``np.random``
  in the process that runs the simulator;
* SurRoL uses PyBullet's default physics client, so one process can hold one
  SurRoL environment.  Use a worker per environment for more.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np

from ..errors import SurgKitError, UnknownIdError
from ..types import ActionField, ActionSpec, EnvSpec, make_obs, spec_from_obs
from .base import SimulatorBackend, SurgEnv, TaskInfo

# Task catalogue of the main branch (surrol/gym/__init__.py), with instructions
# written for language-conditioned policies.
_TASKS = {
    "NeedleReach-v0": ("PSM", "move the instrument tip to the needle", 50),
    "GauzeRetrieve-v0": ("PSM", "pick up the gauze and lift it to the target", 50),
    "NeedlePick-v0": ("PSM", "pick up the needle and lift it to the target", 50),
    "PegTransfer-v0": ("PSM", "move the block from one peg to the target peg", 50),
    "NeedleRegrasp-v0": ("2x PSM", "hand the needle from one instrument to the other", 50),
    "BiPegTransfer-v0": ("2x PSM", "pass the block between the instruments and place it on the target peg", 50),
    "ECMReach-v0": ("ECM", "move the endoscope to the target position", 50),
    "MisOrient-v0": ("ECM", "rotate the endoscope to correct the view orientation", 50),
    "StaticTrack-v0": ("ECM", "centre the static target in the endoscope view", 50),
    "ActiveTrack-v0": ("ECM", "keep the moving target centred in the endoscope view", 500),
}

_PSM_FIELDS = (
    ("delta_position", 3, "tool-tip displacement in the world frame, scaled by SurRoL"),
    ("delta_rotation", 1, "yaw (or pitch, for bimanual tasks) increment, scaled by SurRoL"),
    ("jaw", 1, "negative closes the jaw, non-negative opens it"),
)


def _action_spec(dim: int, robot: str) -> ActionSpec:
    fields: List[ActionField] = []
    if robot.endswith("PSM") and dim % 5 == 0:
        arms = dim // 5
        offset = 0
        for arm in range(arms):
            prefix = "" if arms == 1 else "psm{}_".format(arm + 1)
            for name, width, text in _PSM_FIELDS:
                fields.append(ActionField(prefix + name, offset, offset + width, text))
                offset += width
        control = "delta_ee_position+delta_rotation+jaw"
    else:
        fields.append(ActionField("camera_motion", 0, dim, "endoscope motion command, see SurRoL's ecm_env.py"))
        control = "ecm_motion"
    return ActionSpec.box(dim, -1.0, 1.0, fields, control=control)


class SurRoLEnv(SurgEnv):
    def __init__(
        self,
        task: str,
        images: bool = True,
        terminate_on_success: bool = False,
        max_episode_steps: Optional[int] = None,
        instruction: Optional[str] = None,
    ) -> None:
        _restore_numpy_aliases()
        try:
            import gym  # noqa: F401  (SurRoL registers its tasks with classic gym)
            import surrol.gym  # noqa: F401  registration is not automatic
        except ImportError as exc:
            raise SurgKitError("cannot import SurRoL: {}".format(exc)) from None

        cls, registered_steps = _task_class(task)
        robot, default_instruction, catalogue_steps = _TASKS.get(task, ("", "", None))
        # 'rgb_array' makes SurRoL connect headless and load the EGL renderer.
        self._env = cls(render_mode="rgb_array")
        self._images = bool(images)
        self._terminate_on_success = bool(terminate_on_success)
        self._max_steps = int(max_episode_steps or registered_steps or catalogue_steps or 50)
        self._instruction = instruction if instruction is not None else default_instruction
        self._raw_obs: Any = None
        self._t = 0
        self._closed = False

        dim = int(self._env.action_space.shape[0])
        self.spec = EnvSpec(
            id="surrol/" + task,
            simulator="surrol",
            task=task,
            robot=("dVRK " + robot) if robot else "dVRK",
            action=_action_spec(dim, robot),
            instruction=self._instruction,
            max_episode_steps=self._max_steps,
            control_hz=None,
            has_oracle=hasattr(self._env, "get_oracle_action"),
        )
        # Observation shapes are only known from an actual observation.
        self._update_spec(self._convert(self._env._get_obs()))

    # -- SurgEnv -----------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            np.random.seed(int(seed) % (2 ** 32))
            if hasattr(self._env, "seed"):
                self._env.seed(int(seed))
        result = self._env.reset()
        # Forks that moved to the Gymnasium API return (obs, info).
        self._raw_obs = result[0] if isinstance(result, tuple) else result
        self._t = 0
        obs = self._convert(self._raw_obs)
        self._update_spec(obs)
        return obs, {}

    def step(self, action):
        action = self.spec.action.clip(action)
        result = self._env.step(action)
        if len(result) == 5:
            raw, reward, terminated, truncated, info = result
            done = bool(terminated) or bool(truncated)
        else:
            raw, reward, done, info = result
        self._raw_obs = raw
        self._t += 1
        out: Dict[str, Any] = {}
        success = None
        if isinstance(info, dict) and info.get("is_success") is not None:
            success = bool(float(info["is_success"]) > 0)
            out["success"] = success
        terminated = bool(self._terminate_on_success and success)
        # SurRoL itself never ends an episode; the registered step limit does.
        truncated = (bool(done) or self._t >= self._max_steps) and not terminated
        return self._convert(raw), float(reward), terminated, truncated, out

    def render(self):
        return np.asarray(self._env.render("rgb_array"))[:, :, :3].astype(np.uint8)

    def oracle_action(self):
        if self._raw_obs is None:
            raise SurgKitError("call reset() before oracle_action()")
        return np.asarray(self._env.get_oracle_action(self._raw_obs), dtype=np.float32)

    def close(self):
        if not self._closed:
            self._closed = True
            self._env.close()

    # -- internals ---------------------------------------------------------

    def _convert(self, raw: Any):
        if isinstance(raw, dict):
            state = {key: raw[key] for key in ("observation", "achieved_goal", "desired_goal") if key in raw}
        else:
            state = {"observation": raw}  # ActiveTrack returns a flat vector
        images = {"scene": self.render()} if self._images else {}
        return make_obs(images=images, state=state, instruction=self._instruction)

    def _update_spec(self, obs) -> None:
        images, state = spec_from_obs(obs)
        self.spec = replace(self.spec, images=images, state=state)


def _restore_numpy_aliases() -> None:
    """Give NumPy >= 1.24 the aliases SurRoL still uses.

    SurRoL declares ``numpy>=1.21.1`` but calls ``np.float`` (the ECM tracking
    tasks, the mask utilities), an alias NumPy removed in 1.24.  A fresh
    install therefore gets a NumPy on which those tasks crash at ``reset``.
    Restoring the alias, which was always the builtin, keeps every task
    usable without pinning an old NumPy in the user's environment.
    """
    for name, builtin in (("float", float), ("int", int), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, builtin)


def _task_class(task: str):
    """The task's class and registered step limit, read from gym's registry."""
    import importlib

    import gym

    try:
        spec = gym.spec(task)
    except Exception:
        raise UnknownIdError(
            "SurRoL has no task {!r}; known to SurgKit: {}".format(task, ", ".join(sorted(_TASKS)))
        ) from None
    entry = getattr(spec, "entry_point", None) or getattr(spec, "_entry_point", None)
    if callable(entry):
        cls = entry
    else:
        module_name, _, attribute = str(entry).partition(":")
        cls = getattr(importlib.import_module(module_name), attribute)
    return cls, getattr(spec, "max_episode_steps", None)


class SurRoLBackend(SimulatorBackend):
    name = "surrol"

    def tasks(self) -> List[TaskInfo]:
        return [
            TaskInfo(task, "dVRK " + robot, text, cameras=True, oracle=True)
            for task, (robot, text, _) in _TASKS.items()
        ]

    def make(self, task: str, **kwargs: Any) -> SurgEnv:
        return SurRoLEnv(task, **kwargs)
