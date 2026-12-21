"""The data that crosses every SurgKit interface.

One observation format and one action format are shared by all simulators and
all frameworks, so that any policy can be run in any simulator:

* an **observation** is a plain ``dict`` with three keys::

      {
          "images": {"endoscope": uint8 (H, W, 3), ...},   # RGB, may be empty
          "state": {"ee_pos": float32 (3,), ...},          # named 1-D vectors
          "instruction": "pick up the needle",             # task in words
      }

* an **action** is a ``float32`` vector of length ``ActionSpec.dim``.  A policy
  may also return a chunk of shape ``(T, dim)``; the rollout loop executes it
  step by step.

Specs describe both, and they survive a JSON round trip, which is how they are
sent between processes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Observation = Dict[str, Any]

OBS_KEYS = ("images", "state", "instruction")


def make_obs(
    images: Optional[Mapping[str, Any]] = None,
    state: Optional[Mapping[str, Any]] = None,
    instruction: str = "",
) -> Observation:
    """Build an observation in the canonical format, converting array types.

    Images become contiguous ``uint8`` arrays of shape ``(H, W, 3)``; a
    greyscale image is repeated over three channels, and float images in
    ``[0, 1]`` are scaled to ``[0, 255]``.  State entries become 1-D
    ``float32`` vectors.
    """
    out_images = {}
    for name, image in (images or {}).items():
        out_images[str(name)] = to_uint8_image(image)
    out_state = {}
    for name, value in (state or {}).items():
        out_state[str(name)] = np.asarray(value, dtype=np.float32).reshape(-1)
    return {"images": out_images, "state": out_state, "instruction": str(instruction)}


def to_uint8_image(image: Any) -> np.ndarray:
    """Convert an image-like array to contiguous RGB ``uint8`` of shape (H, W, 3)."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise ValueError("an image must have 2 or 3 dimensions, got shape {}".format(arr.shape))
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.shape[2] != 3:
        raise ValueError("an image must have 1, 3 or 4 channels, got shape {}".format(arr.shape))
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            # Float images are taken to be in [0, 1], the convention of every
            # renderer wrapped here; values outside are clipped.
            arr = np.clip(arr, 0.0, 1.0) * 255.0 + 0.5
        else:
            arr = np.clip(arr, 0, 255)
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def check_obs(obs: Any, spec: Optional["EnvSpec"] = None) -> None:
    """Raise ``ValueError`` if ``obs`` is not a canonical observation.

    With ``spec``, the image and state entries must also match it in name and
    shape.  Adapters are tested with this function.
    """
    if not isinstance(obs, dict):
        raise ValueError("an observation must be a dict, got {}".format(type(obs).__name__))
    for key in OBS_KEYS:
        if key not in obs:
            raise ValueError("observation lacks the key {!r}".format(key))
    if not isinstance(obs["instruction"], str):
        raise ValueError("observation['instruction'] must be a str")
    for name, image in obs["images"].items():
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise ValueError("image {!r} must be a uint8 ndarray".format(name))
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image {!r} must have shape (H, W, 3), got {}".format(name, image.shape))
    for name, value in obs["state"].items():
        if not isinstance(value, np.ndarray) or value.dtype != np.float32 or value.ndim != 1:
            raise ValueError("state {!r} must be a 1-D float32 ndarray".format(name))
    if spec is None:
        return
    for kind, declared in (("images", spec.images), ("state", spec.state)):
        got = obs[kind]
        if set(got) != set(declared):
            raise ValueError(
                "observation {} {} do not match the spec {}".format(
                    kind, sorted(got), sorted(declared)
                )
            )
        for name, array_spec in declared.items():
            if tuple(got[name].shape) != tuple(array_spec.shape):
                raise ValueError(
                    "{} {!r} has shape {}, the spec says {}".format(
                        kind, name, got[name].shape, array_spec.shape
                    )
                )


@dataclass(frozen=True)
class ArraySpec:
    """Shape and meaning of one image or state entry."""

    shape: Tuple[int, ...]
    dtype: str = "float32"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"shape": list(self.shape), "dtype": self.dtype, "description": self.description}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArraySpec":
        return cls(
            shape=tuple(int(n) for n in data["shape"]),
            dtype=str(data.get("dtype", "float32")),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class ActionField:
    """A named slice ``[start, stop)`` of the action vector."""

    name: str
    start: int
    stop: int
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "start": self.start,
            "stop": self.stop,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ActionField":
        return cls(
            name=str(data["name"]),
            start=int(data["start"]),
            stop=int(data["stop"]),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class ActionSpec:
    """The action vector a simulator expects.

    ``control`` names the representation in words a person can check against a
    policy's output (for example ``"delta_ee_position+jaw"``); SurgKit does not
    convert between representations by itself.
    """

    dim: int
    low: Tuple[float, ...]
    high: Tuple[float, ...]
    fields: Tuple[ActionField, ...] = ()
    control: str = "unspecified"
    description: str = ""

    def __post_init__(self) -> None:
        if len(self.low) != self.dim or len(self.high) != self.dim:
            raise ValueError("low and high must have length dim={}".format(self.dim))
        for f in self.fields:
            if not 0 <= f.start < f.stop <= self.dim:
                raise ValueError("action field {!r} is outside [0, {})".format(f.name, self.dim))

    @classmethod
    def box(
        cls,
        dim: int,
        low: Any = -1.0,
        high: Any = 1.0,
        fields: Sequence[ActionField] = (),
        control: str = "unspecified",
        description: str = "",
    ) -> "ActionSpec":
        """An action of ``dim`` numbers bounded by ``low`` and ``high`` (scalars or vectors)."""
        lo = np.broadcast_to(np.asarray(low, dtype=np.float64), (dim,))
        hi = np.broadcast_to(np.asarray(high, dtype=np.float64), (dim,))
        return cls(
            dim=int(dim),
            low=tuple(float(v) for v in lo),
            high=tuple(float(v) for v in hi),
            fields=tuple(fields),
            control=control,
            description=description,
        )

    @property
    def bounded(self) -> bool:
        return bool(np.all(np.isfinite(self.low)) and np.all(np.isfinite(self.high)))

    def zeros(self) -> np.ndarray:
        return np.zeros(self.dim, dtype=np.float32)

    def validate(self, action: Any) -> np.ndarray:
        """Return ``action`` as float32 of shape ``(dim,)`` or raise ``ValueError``."""
        arr = np.asarray(action, dtype=np.float32)
        if arr.shape != (self.dim,):
            raise ValueError(
                "expected an action of shape ({},), got {}".format(self.dim, arr.shape)
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("the action contains NaN or infinity")
        return arr

    def clip(self, action: Any) -> np.ndarray:
        arr = self.validate(action)
        return np.clip(arr, np.asarray(self.low, np.float32), np.asarray(self.high, np.float32))

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """A random action: uniform inside finite bounds, standard normal elsewhere."""
        low = np.asarray(self.low, dtype=np.float64)
        high = np.asarray(self.high, dtype=np.float64)
        finite = np.isfinite(low) & np.isfinite(high)
        out = rng.standard_normal(self.dim)
        uniform = rng.uniform(np.where(finite, low, 0.0), np.where(finite, high, 1.0))
        out = np.where(finite, uniform, out)
        return out.astype(np.float32)

    def field(self, name: str) -> slice:
        for f in self.fields:
            if f.name == name:
                return slice(f.start, f.stop)
        raise KeyError("the action has no field {!r}; fields: {}".format(name, self.field_names))

    @property
    def field_names(self) -> List[str]:
        return [f.name for f in self.fields]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "low": list(self.low),
            "high": list(self.high),
            "fields": [f.to_dict() for f in self.fields],
            "control": self.control,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ActionSpec":
        return cls(
            dim=int(data["dim"]),
            low=tuple(float(v) for v in data["low"]),
            high=tuple(float(v) for v in data["high"]),
            fields=tuple(ActionField.from_dict(f) for f in data.get("fields", ())),
            control=str(data.get("control", "unspecified")),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class EnvSpec:
    """Everything a policy or an evaluation needs to know about an environment."""

    id: str
    simulator: str
    task: str
    action: ActionSpec
    images: Dict[str, ArraySpec] = field(default_factory=dict)
    state: Dict[str, ArraySpec] = field(default_factory=dict)
    robot: str = ""
    instruction: str = ""
    max_episode_steps: Optional[int] = None
    control_hz: Optional[float] = None
    has_oracle: bool = False
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "simulator": self.simulator,
            "task": self.task,
            "action": self.action.to_dict(),
            "images": {k: v.to_dict() for k, v in self.images.items()},
            "state": {k: v.to_dict() for k, v in self.state.items()},
            "robot": self.robot,
            "instruction": self.instruction,
            "max_episode_steps": self.max_episode_steps,
            "control_hz": self.control_hz,
            "has_oracle": self.has_oracle,
            "extras": dict(self.extras),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnvSpec":
        steps = data.get("max_episode_steps")
        hz = data.get("control_hz")
        return cls(
            id=str(data["id"]),
            simulator=str(data["simulator"]),
            task=str(data["task"]),
            action=ActionSpec.from_dict(data["action"]),
            images={k: ArraySpec.from_dict(v) for k, v in data.get("images", {}).items()},
            state={k: ArraySpec.from_dict(v) for k, v in data.get("state", {}).items()},
            robot=str(data.get("robot", "")),
            instruction=str(data.get("instruction", "")),
            max_episode_steps=None if steps is None else int(steps),
            control_hz=None if hz is None else float(hz),
            has_oracle=bool(data.get("has_oracle", False)),
            extras=dict(data.get("extras", {})),
        )


def spec_from_obs(obs: Observation) -> Tuple[Dict[str, ArraySpec], Dict[str, ArraySpec]]:
    """Derive the image and state specs from one observation.

    Adapters use this after the first reset, when a simulator does not declare
    its observation layout ahead of time.
    """
    images = {k: ArraySpec(tuple(v.shape), "uint8") for k, v in obs["images"].items()}
    state = {k: ArraySpec(tuple(v.shape), "float32") for k, v in obs["state"].items()}
    return images, state
