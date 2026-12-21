"""Shared machinery for simulators built on NVIDIA Isaac Lab.

ORBIT-Surgical, SonoGym and Isaac for Healthcare are all Isaac Lab
extensions, but each pins a different Isaac Sim / Isaac Lab generation:

==================  ==========  ===========  ==================  ========
simulator           Isaac Sim   Isaac Lab    Python package      Python
==================  ==========  ===========  ==================  ========
ORBIT-Surgical      4.1         1.x          ``omni.isaac.lab``  3.10
SonoGym             4.5         2.1          ``isaaclab``        3.10
Isaac for Health.   6.2         3.0 + Arena  ``isaaclab``        3.12
==================  ==========  ===========  ==================  ========

They can therefore never be imported into one interpreter, and Isaac Sim
allows one application per process.  SurgKit's answer is one worker process
per environment (see :mod:`surgkit.remote`); this module is what runs inside
that worker.  It hides three things every Isaac Lab environment has in common:
the application must be started before anything else is imported, tensors are
batched and live on the GPU, and observations are grouped dictionaries.
"""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from ..errors import SurgKitError
from ..registry import _findable
from ..types import ActionSpec, EnvSpec, make_obs, spec_from_obs, to_uint8_image
from .base import SurgEnv

_APP: Any = None
_ENV_OPEN = False


def lab_namespace(preferred: Optional[str] = None) -> str:
    """``"isaaclab"`` (Isaac Lab >= 2) or ``"omni.isaac.lab"`` (1.x), whichever is installed."""
    candidates = [preferred] if preferred else []
    candidates += ["isaaclab", "omni.isaac.lab"]
    for name in candidates:
        if name and _findable(name):
            return name
    raise SurgKitError("Isaac Lab is not installed in this environment")


def launch_app(launcher_args: Any = None, *, namespace: Optional[str] = None, **kwargs: Any) -> Any:
    """Start Isaac Sim once per process and return the application object.

    ``launcher_args`` is a dict or an ``argparse.Namespace`` for Isaac Lab's
    ``AppLauncher``; keyword arguments are merged into a dict.  A second call
    returns the running application and ignores its arguments, because Isaac
    Sim cannot be restarted or reconfigured within a process.
    """
    global _APP
    if _APP is not None:
        return _APP
    module = importlib.import_module(lab_namespace(namespace) + ".app")
    if launcher_args is None:
        launcher_args = dict(kwargs)
    elif isinstance(launcher_args, dict):
        launcher_args = dict(launcher_args, **kwargs)
    _APP = module.AppLauncher(launcher_args).app
    return _APP


def claim_single_env() -> None:
    """Refuse a second Isaac environment in this process, with advice."""
    global _ENV_OPEN
    if _ENV_OPEN:
        raise SurgKitError(
            "this process already holds an Isaac Lab environment, and Isaac Sim supports "
            "one at a time. Run each environment in its own worker: configure "
            "`python = ...` for the simulator, or pass python=sys.executable to surgkit.make."
        )
    _ENV_OPEN = True


def to_numpy(value: Any) -> np.ndarray:
    """A tensor (any device) or array-like as a NumPy array."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def looks_like_image(array: np.ndarray) -> bool:
    """Heuristic for an unbatched camera image: (H, W, C) with C in {1, 3, 4}."""
    return array.ndim == 3 and array.shape[2] in (1, 3, 4) and min(array.shape[:2]) >= 16


def image_from_array(array: np.ndarray) -> np.ndarray:
    """Camera data as uint8 RGB.  Float data above 1 is taken to be on the 0-255 scale."""
    if np.issubdtype(array.dtype, np.floating) and array.size and float(np.nanmax(array)) > 1.0:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return to_uint8_image(array)


def split_observation(obs: Any, env_index: int = 0) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Turn Isaac Lab's grouped, batched observation into (images, state).

    ``{"policy": tensor}`` becomes ``state["policy"]``; a group of named terms
    ``{"policy": {"joint_pos": ...}}`` becomes one entry per term, the group
    name being kept as a prefix only when there are several groups.  Terms
    shaped like images go to ``images``; ``None`` terms (cameras switched off)
    are dropped.
    """
    images: Dict[str, np.ndarray] = {}
    state: Dict[str, np.ndarray] = {}
    groups = obs if isinstance(obs, dict) else {"policy": obs}
    several = len(groups) > 1
    for group, content in groups.items():
        terms = content if isinstance(content, dict) else {None: content}
        for term, value in terms.items():
            if value is None:
                continue
            if term is None:
                name = str(group)
            else:
                name = "{}.{}".format(group, term) if several else str(term)
            array = to_numpy(value)[env_index]
            if looks_like_image(array):
                images[name] = image_from_array(array)
            else:
                state[name] = array.astype(np.float32).reshape(-1)
    return images, state


def action_spec_from_env(unwrapped: Any, gym_env: Any, control: str, description: str = "") -> ActionSpec:
    """The per-environment action layout of an Isaac Lab environment."""
    space = getattr(unwrapped, "single_action_space", None) or gym_env.action_space
    dim = int(space.shape[-1])
    low = np.asarray(getattr(space, "low", -np.inf), dtype=np.float64).reshape(-1)[-dim:]
    high = np.asarray(getattr(space, "high", np.inf), dtype=np.float64).reshape(-1)[-dim:]
    return ActionSpec.box(dim, low, high, control=control, description=description)


class IsaacLabEnv(SurgEnv):
    """Presents a single-instance Isaac Lab environment as a :class:`SurgEnv`.

    Parameters that adapt it to a particular simulator:

    ``observe``
        ``fn(raw_obs, unwrapped) -> (images, state)``; default
        :func:`split_observation`.
    ``success``
        ``fn(unwrapped) -> Optional[bool]`` evaluated after every step; the
        result is reported as ``info["success"]`` (omitted when ``None``).
    ``metrics``
        ``fn(unwrapped) -> Dict[str, float]`` reported as ``info["metrics"]``.
    ``render_camera``
        Name of the image returned by :meth:`render`.

    Isaac Lab resets an environment inside ``step`` when its episode ends, so
    the observation returned together with ``terminated`` or ``truncated``
    already belongs to the next episode; ``success`` and ``metrics`` are read
    from buffers that still describe the finished one.
    """

    def __init__(
        self,
        gym_env: Any,
        *,
        env_id: str,
        simulator: str,
        task: str,
        control: str,
        robot: str = "",
        instruction: str = "",
        observe: Optional[Callable[[Any, Any], Tuple[Dict[str, Any], Dict[str, Any]]]] = None,
        success: Optional[Callable[[Any], Optional[bool]]] = None,
        metrics: Optional[Callable[[Any], Dict[str, float]]] = None,
        render_camera: Optional[str] = None,
        max_episode_steps: Optional[int] = None,
        action_description: str = "",
        has_oracle: bool = False,
    ) -> None:
        import torch

        self._torch = torch
        self._gym_env = gym_env
        self._unwrapped = gym_env.unwrapped
        num_envs = int(getattr(self._unwrapped, "num_envs", 1))
        if num_envs != 1:
            raise SurgKitError(
                "SurgKit drives one environment instance per process, but {} was created "
                "with num_envs={}".format(env_id, num_envs)
            )
        self._device = getattr(self._unwrapped, "device", "cpu")
        self._observe = observe or (lambda raw, unwrapped: split_observation(raw))
        self._success = success
        self._metrics = metrics
        self._render_camera = render_camera
        self._instruction = instruction
        self._last_images: Dict[str, np.ndarray] = {}
        self._closed = False

        if max_episode_steps is None:
            limit = getattr(self._unwrapped, "max_episode_length", None)
            max_episode_steps = int(limit) if limit is not None else None
        step_dt = getattr(self._unwrapped, "step_dt", None)
        self.spec = EnvSpec(
            id=env_id,
            simulator=simulator,
            task=task,
            robot=robot,
            action=action_spec_from_env(self._unwrapped, gym_env, control, action_description),
            instruction=instruction,
            max_episode_steps=max_episode_steps,
            control_hz=(1.0 / float(step_dt)) if step_dt else None,
            has_oracle=has_oracle,
        )

    def reset(self, *, seed=None, options=None):
        raw, _ = self._gym_env.reset(seed=seed, options=options)
        obs = self._convert(raw)
        images, state = spec_from_obs(obs)
        self.spec = replace(self.spec, images=images, state=state)
        return obs, {}

    def step(self, action):
        action = self.spec.action.validate(action)
        tensor = self._torch.as_tensor(action, dtype=self._torch.float32, device=self._device)
        raw, reward, terminated, truncated, _ = self._gym_env.step(tensor.unsqueeze(0))
        info: Dict[str, Any] = {}
        if self._success is not None:
            flag = self._success(self._unwrapped)
            if flag is not None:
                info["success"] = bool(flag)
        if self._metrics is not None:
            values = self._metrics(self._unwrapped)
            if values:
                info["metrics"] = {k: float(v) for k, v in values.items()}
        return (
            self._convert(raw),
            float(to_numpy(reward).reshape(-1)[0]),
            bool(to_numpy(terminated).reshape(-1)[0]),
            bool(to_numpy(truncated).reshape(-1)[0]),
            info,
        )

    def render(self):
        if not self._last_images:
            return None
        if self._render_camera and self._render_camera in self._last_images:
            return self._last_images[self._render_camera]
        return next(iter(self._last_images.values()))

    def close(self):
        global _ENV_OPEN
        if not self._closed:
            self._closed = True
            _ENV_OPEN = False
            self._gym_env.close()

    def _convert(self, raw: Any):
        images, state = self._observe(raw, self._unwrapped)
        obs = make_obs(images=images, state=state, instruction=self._instruction)
        self._last_images = obs["images"]
        return obs


def termination_flag(name: str) -> Callable[[Any], Optional[bool]]:
    """A ``success`` function reading a manager-based termination term by name."""

    def read(unwrapped: Any) -> Optional[bool]:
        manager = getattr(unwrapped, "termination_manager", None)
        if manager is None:
            return None
        try:
            return bool(to_numpy(manager.get_term(name)).reshape(-1)[0])
        except (KeyError, ValueError):
            return None

    return read


def parse_env_cfg(namespace: str, task: str, device: str, use_fabric: bool = True) -> Any:
    """Isaac Lab's ``parse_env_cfg`` for one environment, across its signature changes."""
    utils = importlib.import_module(namespace + "_tasks.utils")
    try:
        return utils.parse_env_cfg(task, device=device, num_envs=1, use_fabric=use_fabric)
    except TypeError:
        # Isaac Lab 1.0 took use_gpu instead of device.
        return utils.parse_env_cfg(
            task, use_gpu=str(device).startswith("cuda"), num_envs=1, use_fabric=use_fabric
        )
