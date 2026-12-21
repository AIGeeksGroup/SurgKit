"""Environment wrappers that work on any simulator.

Because every simulator speaks the same observation and action format, a
perturbation is written once and applies everywhere.  These wrappers are the
building blocks of robustness experiments: the same corruption, at the same
strength, in four simulators.

Every random wrapper draws from its own generator, reseeded at each ``reset``
from the episode seed, so that a perturbed episode is reproducible and two
policies evaluated on the same seed see the same perturbation.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .simulators.base import SurgEnv, Wrapper
from .types import Observation


def _copy_obs(obs: Observation) -> Observation:
    return {
        "images": dict(obs["images"]),
        "state": dict(obs["state"]),
        "instruction": obs["instruction"],
    }


class _Seeded(Wrapper):
    """Wrapper with a generator derived from the episode seed and a fixed salt."""

    _salt = 0

    def __init__(self, env: SurgEnv) -> None:
        super().__init__(env)
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is None:
            self._rng = np.random.default_rng()
        else:
            self._rng = np.random.default_rng([int(seed), self._salt])
        self._on_reset()
        obs, info = self.env.reset(seed=seed, options=options)
        return self._observe(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(self._act(action))
        return self._observe(obs), reward, terminated, truncated, info

    def _on_reset(self) -> None:
        pass

    def _observe(self, obs: Observation) -> Observation:
        return obs

    def _act(self, action: Any) -> Any:
        return action


class TimeLimit(Wrapper):
    """Truncate episodes after ``max_steps`` steps."""

    def __init__(self, env: SurgEnv, max_steps: int) -> None:
        super().__init__(env)
        self._max_steps = int(max_steps)
        self._t = 0

    def reset(self, *, seed=None, options=None):
        self._t = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._t += 1
        if self._t >= self._max_steps and not terminated:
            truncated = True
        return obs, reward, terminated, truncated, info


class ImageNoise(_Seeded):
    """Add zero-mean Gaussian noise of standard deviation ``sigma`` (0-255 scale)."""

    _salt = 101

    def __init__(self, env: SurgEnv, sigma: float = 10.0, cameras: Optional[Sequence[str]] = None) -> None:
        super().__init__(env)
        self.sigma = float(sigma)
        self.cameras = None if cameras is None else set(cameras)

    def _observe(self, obs):
        out = _copy_obs(obs)
        for name, image in obs["images"].items():
            if self.cameras is not None and name not in self.cameras:
                continue
            noisy = image.astype(np.float32) + self._rng.normal(0.0, self.sigma, image.shape)
            out["images"][name] = np.clip(noisy + 0.5, 0, 255).astype(np.uint8)
        return out


class ImageBrightness(Wrapper):
    """Scale image intensity by ``gain`` and shift it by ``bias`` (0-255 scale).

    ``gain < 1`` mimics a dim light source, ``gain > 1`` overexposure.
    """

    def __init__(self, env: SurgEnv, gain: float = 1.0, bias: float = 0.0, cameras: Optional[Sequence[str]] = None) -> None:
        super().__init__(env)
        self.gain = float(gain)
        self.bias = float(bias)
        self.cameras = None if cameras is None else set(cameras)

    def _observe(self, obs):
        out = _copy_obs(obs)
        for name, image in obs["images"].items():
            if self.cameras is not None and name not in self.cameras:
                continue
            scaled = image.astype(np.float32) * self.gain + self.bias
            out["images"][name] = np.clip(scaled + 0.5, 0, 255).astype(np.uint8)
        return out

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._observe(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._observe(obs), reward, terminated, truncated, info


class ImageOcclusion(_Seeded):
    """Cover a random rectangle of each image, as blood, smoke or a tool would.

    ``fraction`` is the covered share of the image area.  The rectangle is
    drawn once per episode and stays in place (``per_step=False``) or is
    redrawn at every step.
    """

    _salt = 102

    def __init__(
        self,
        env: SurgEnv,
        fraction: float = 0.1,
        colour: Sequence[int] = (0, 0, 0),
        per_step: bool = False,
        cameras: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(env)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be in [0, 1]")
        self.fraction = float(fraction)
        self.colour = np.asarray(colour, dtype=np.uint8)
        self.per_step = bool(per_step)
        self.cameras = None if cameras is None else set(cameras)
        self._boxes: Dict[str, tuple] = {}

    def _on_reset(self) -> None:
        self._boxes = {}

    def _box(self, name: str, shape: tuple) -> tuple:
        if self.per_step or name not in self._boxes:
            h, w = shape[0], shape[1]
            side = np.sqrt(self.fraction)
            bh, bw = max(int(round(h * side)), 0), max(int(round(w * side)), 0)
            y0 = int(self._rng.integers(0, h - bh + 1))
            x0 = int(self._rng.integers(0, w - bw + 1))
            self._boxes[name] = (y0, x0, bh, bw)
        return self._boxes[name]

    def _observe(self, obs):
        out = _copy_obs(obs)
        for name, image in obs["images"].items():
            if self.cameras is not None and name not in self.cameras:
                continue
            y0, x0, bh, bw = self._box(name, image.shape)
            covered = image.copy()
            covered[y0 : y0 + bh, x0 : x0 + bw] = self.colour
            out["images"][name] = covered
        return out


class StateNoise(_Seeded):
    """Add Gaussian noise to the state vectors (sensor noise)."""

    _salt = 103

    def __init__(self, env: SurgEnv, sigma: float = 0.01, keys: Optional[Sequence[str]] = None) -> None:
        super().__init__(env)
        self.sigma = float(sigma)
        self.keys = None if keys is None else set(keys)

    def _observe(self, obs):
        out = _copy_obs(obs)
        for name, value in obs["state"].items():
            if self.keys is not None and name not in self.keys:
                continue
            noise = self._rng.normal(0.0, self.sigma, value.shape)
            out["state"][name] = (value + noise).astype(np.float32)
        return out


class ActionNoise(_Seeded):
    """Add Gaussian noise to every action before it reaches the simulator."""

    _salt = 104

    def __init__(self, env: SurgEnv, sigma: float = 0.05) -> None:
        super().__init__(env)
        self.sigma = float(sigma)

    def _act(self, action):
        arr = np.asarray(action, dtype=np.float32)
        noisy = arr + self._rng.normal(0.0, self.sigma, arr.shape).astype(np.float32)
        return self.env.spec.action.clip(noisy) if self.env.spec.action.bounded else noisy


class ActionDelay(Wrapper):
    """Apply each action ``steps`` control steps late (communication latency).

    Until the first delayed action arrives the zero action is applied.
    """

    def __init__(self, env: SurgEnv, steps: int = 1) -> None:
        super().__init__(env)
        if steps < 0:
            raise ValueError("steps must be >= 0")
        self.steps = int(steps)
        self._queue: deque = deque()

    def reset(self, *, seed=None, options=None):
        self._queue = deque(self.env.spec.action.zeros() for _ in range(self.steps))
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        self._queue.append(np.asarray(action, dtype=np.float32))
        return self.env.step(self._queue.popleft())


class InstructionOverride(Wrapper):
    """Replace the language instruction (paraphrase and prompt-sensitivity tests)."""

    def __init__(self, env: SurgEnv, instruction: str) -> None:
        super().__init__(env)
        self.instruction = str(instruction)

    def _observe(self, obs):
        out = _copy_obs(obs)
        out["instruction"] = self.instruction
        return out

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._observe(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._observe(obs), reward, terminated, truncated, info


class PerceptionOverlay(Wrapper):
    """Run a perception model on a camera and add its outputs to the observation.

    Each output array ``name`` of ``perception.predict(image)`` that is an
    image-sized label mask (integer or boolean) is stored as
    ``images["<camera>.<name>"]``, shown white-on-black; other outputs, such
    as probability maps and scores, are stored flattened under
    ``state["<camera>.<name>"]``.  The wrapped spec is not updated, because
    output shapes are only known after the first prediction.
    """

    def __init__(self, env: SurgEnv, perception: Any, camera: str, **predict_kwargs: Any) -> None:
        super().__init__(env)
        self.perception = perception
        self.camera = camera
        self.predict_kwargs = predict_kwargs

    def _observe(self, obs):
        out = _copy_obs(obs)
        image = obs["images"][self.camera]
        for name, value in self.perception.predict(image, **self.predict_kwargs).items():
            arr = np.asarray(value)
            key = "{}.{}".format(self.camera, name)
            is_labels = arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.integer)
            if arr.ndim == 2 and arr.shape == image.shape[:2] and is_labels:
                mask = (arr > 0).astype(np.uint8) * 255
                out["images"][key] = np.repeat(mask[:, :, None], 3, axis=2)
            elif arr.ndim == 3 and arr.shape == image.shape and arr.dtype == np.uint8:
                out["images"][key] = arr
            else:
                out["state"][key] = arr.astype(np.float32).reshape(-1)
        return out

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._observe(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._observe(obs), reward, terminated, truncated, info


#: Wrappers that can be named in a benchmark config file.
WRAPPERS: Dict[str, Callable[..., SurgEnv]] = {
    "time_limit": TimeLimit,
    "image_noise": ImageNoise,
    "image_brightness": ImageBrightness,
    "image_occlusion": ImageOcclusion,
    "state_noise": StateNoise,
    "action_noise": ActionNoise,
    "action_delay": ActionDelay,
    "instruction": InstructionOverride,
}


def apply_wrappers(env: SurgEnv, specs: Sequence[Mapping[str, Any]]) -> SurgEnv:
    """Wrap ``env`` as described by ``[{"type": name, **arguments}, ...]``, in order."""
    for spec in specs:
        arguments = dict(spec)
        try:
            kind = arguments.pop("type")
        except KeyError:
            raise ValueError("a wrapper description needs a 'type': {}".format(dict(spec))) from None
        if kind not in WRAPPERS:
            raise ValueError("unknown wrapper {!r}; known: {}".format(kind, ", ".join(sorted(WRAPPERS))))
        env = WRAPPERS[kind](env, **arguments)
    return env


def wrapper_names() -> List[str]:
    return sorted(WRAPPERS)
