"""Adapter for GR00T-H, NVIDIA's surgical vision-language-action model.

https://github.com/NVIDIA-Medtech/GR00T-H -- written against upstream commit
``d8369db`` ("Add GR00T-H N1.7 support").

Two ways to reach the model:

* **in this process** (``host=None``): imports ``gr00t`` and loads the
  checkpoint; needs GR00T-H's own environment (Python 3.10, PyTorch 2.7.1);
* **through GR00T-H's own inference server** (``host="..."``): start
  ``python gr00t/eval/run_gr00t_server.py --model-path ... --embodiment-tag ...``
  in GR00T-H's environment and connect to it.  The client here speaks that
  server's ZeroMQ/msgpack protocol without importing ``gr00t``, so it runs in
  any environment that has ``pyzmq`` and ``msgpack``.

What you must know before expecting sensible actions:

* A checkpoint only supports the embodiments it was trained on.  The released
  ``nvidia/GR00T-H-N1.7`` covers real surgical robots of the Open-H dataset;
  **none of the four simulators is among them**, so a simulator needs a
  checkpoint fine-tuned on demonstrations from it (GR00T's ``new_embodiment``
  tag).
* GR00T-H returns *absolute* end-effector targets in the embodiment's own
  units and rotation format, as a chunk of future steps.  Simulators mostly
  take *relative* commands.  The conversion depends on both sides, so it is a
  function you provide (``action_transform``); without one, the model's
  action keys are concatenated as they are and must already match the
  simulator's action layout.
* The model requires every state key of its embodiment in the observation,
  including keys it ignores, because absolute actions are decoded relative to
  the current pose.
"""

from __future__ import annotations

import io
import json
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from ..errors import SurgKitError
from ..registry import resolve
from ..types import Observation
from .base import Policy

ActionTransform = Callable[[Dict[str, np.ndarray], Observation], np.ndarray]


def _field(config: Any, name: str) -> Any:
    """Read a ModalityConfig field from the object or from its msgpack dict form."""
    if isinstance(config, Mapping):
        return config[name]
    return getattr(config, name)


class _ZmqClient:
    """Minimal client for GR00T's ``PolicyServer`` (gr00t/policy/server_client.py)."""

    def __init__(self, host: str, port: int, timeout_ms: int, api_token: Optional[str]) -> None:
        try:
            import msgpack
            import zmq
        except ImportError as exc:
            raise SurgKitError(
                "connecting to a GR00T-H server needs pyzmq and msgpack ({})".format(exc)
            ) from None
        self._msgpack = msgpack
        self._zmq = zmq
        self._address = "tcp://{}:{}".format(host, port)
        self._timeout_ms = int(timeout_ms)
        self._token = api_token
        self._context = zmq.Context()
        self._socket = None
        self._connect()

    def _connect(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
        self._socket = self._context.socket(self._zmq.REQ)
        self._socket.setsockopt(self._zmq.RCVTIMEO, self._timeout_ms)
        self._socket.setsockopt(self._zmq.SNDTIMEO, self._timeout_ms)
        self._socket.setsockopt(self._zmq.LINGER, 0)
        self._socket.connect(self._address)

    @staticmethod
    def _encode(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            buffer = io.BytesIO()
            np.save(buffer, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buffer.getvalue()}
        return obj

    @staticmethod
    def _decode(obj: Any) -> Any:
        if isinstance(obj, dict):
            if "__ndarray_class__" in obj:
                return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
            if "__ModalityConfig_class__" in obj:
                return obj["as_json"]
        return obj

    def call(self, endpoint: str, data: Optional[dict] = None, requires_input: bool = True) -> Any:
        request: Dict[str, Any] = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        if self._token:
            request["api_token"] = self._token
        try:
            self._socket.send(self._msgpack.packb(request, default=self._encode))
            message = self._socket.recv()
        except self._zmq.error.Again:
            # A REQ socket that timed out cannot send again; replace it.
            self._connect()
            raise SurgKitError(
                "the GR00T-H server at {} did not answer within {} ms".format(
                    self._address, self._timeout_ms
                )
            ) from None
        if message == b"ERROR":
            raise SurgKitError("the GR00T-H server reported an error")
        response = self._msgpack.unpackb(message, object_hook=self._decode)
        if isinstance(response, dict) and "error" in response:
            raise SurgKitError("GR00T-H server error: {}".format(response["error"]))
        return response

    def get_modality_config(self) -> Dict[str, Any]:
        return self.call("get_modality_config", requires_input=False)

    def get_action(self, observation: Dict[str, Any]) -> Any:
        action, info = self.call("get_action", {"observation": observation, "options": None})
        return action, info

    def reset(self) -> None:
        self.call("reset", {"options": None})

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        self._context.term()


def _known_embodiments(model_path: str) -> str:
    """For an error message: the embodiments a local checkpoint has statistics for."""
    try:
        with open(os.path.join(model_path, "statistics.json")) as handle:
            tags = sorted(json.load(handle))
    except (OSError, ValueError):
        return "; its statistics.json lists them."
    return ". {} has: {}.".format(model_path, ", ".join(tags))


class GrootHPolicy(Policy):
    """GR00T-H as a SurgKit policy.

    Parameters
    ----------
    model_path:
        Local checkpoint directory or Hugging Face repo id (in-process mode).
    embodiment_tag:
        The embodiment the checkpoint is to act as, e.g. ``"hamlyn_dvrk_30hz"``.
        Required when the model is loaded here; a checkpoint acts only as an
        embodiment it has statistics for (the released N1.7 has none for
        ``new_embodiment``).
    host, port:
        Connect to a running GR00T-H server instead of loading the model.
    cameras:
        ``{model video key: SurgKit image name}``.  Defaults to matching
        names, or to the only camera when both sides have exactly one.
    state:
        ``{model state key: source}`` where a source is a SurgKit state name,
        ``[name, start, stop]`` for a slice of one, ``{"concat": [source, ...]}``
        to join several, or ``{"zeros": dim}`` for a key the simulator cannot
        provide.  Defaults to matching names.  The model decodes its relative
        pose actions against the pose in the state, so zeros (or anything that
        is not the robot's real pose) for a pose key give meaningless actions.
    action_keys:
        Model action keys to concatenate, in order, into the action vector.
        Defaults to the checkpoint's order.
    action_transform:
        ``fn(actions, obs) -> array (T, dim)`` converting the model's output
        (``{key: array (T, D)}``, absolute targets) into the simulator's
        action layout; a function or its ``"module:function"`` path.
    instruction:
        Overrides the environment's task instruction.
    seed:
        The model samples its actions; with a seed (default 0) the sampling is
        re-seeded at every ``reset()``, so an evaluation repeats exactly.
        ``None`` leaves the random state alone.  Has no effect on a model
        behind ``host``: seed that server yourself.

    After construction, ``action_keys`` and ``action_horizon`` describe the
    output, and ``action_offsets[k]`` says how many steps after the observation
    the ``k``-th action of a chunk applies (0, 1, 2, ... for most embodiments).
    """

    def __init__(
        self,
        model_path: str = "nvidia/GR00T-H-N1.7",
        embodiment_tag: Optional[str] = None,
        *,
        device: str = "cuda:0",
        host: Optional[str] = None,
        port: int = 5555,
        timeout_ms: int = 60000,
        api_token: Optional[str] = None,
        cameras: Optional[Mapping[str, str]] = None,
        state: Optional[Mapping[str, Any]] = None,
        action_keys: Optional[Sequence[str]] = None,
        action_transform: Union[str, ActionTransform, None] = None,
        instruction: Optional[str] = None,
        strict: bool = True,
        seed: Optional[int] = 0,
    ) -> None:
        self._seed = None if host or seed is None else int(seed)
        self._cameras = dict(cameras) if cameras else None
        self._state = dict(state) if state else None
        self._instruction = instruction
        if isinstance(action_transform, str):
            action_transform = resolve(action_transform)
        self._transform = action_transform
        if host:
            self._backend: Any = _ZmqClient(host, port, timeout_ms, api_token)
        else:
            try:
                from gr00t.policy import Gr00tPolicy
            except ImportError as exc:
                raise SurgKitError(
                    "cannot import gr00t ({}); run this in GR00T-H's environment, or start "
                    "its inference server and pass host=...".format(exc)
                ) from None
            if not embodiment_tag:
                raise SurgKitError(
                    "pass embodiment_tag=...: a GR00T-H checkpoint acts as one of the embodiments "
                    "it was trained on{}".format(_known_embodiments(model_path))
                )
            try:
                self._backend = Gr00tPolicy(
                    embodiment_tag=embodiment_tag, model_path=model_path, device=device, strict=strict
                )
            except OSError as exc:
                if "gated repo" not in str(exc):
                    raise
                # GR00T-H N1.7 builds its backbone from nvidia/Cosmos-Reason2-2B.
                raise SurgKitError(
                    "loading {} needs a gated Hugging Face repository: accept its terms on "
                    "huggingface.co with your account and set HF_TOKEN, then try again. "
                    "Hugging Face said: {}".format(model_path, " ".join(str(exc).split())[:400])
                ) from None
        config = self._backend.get_modality_config()
        self.video_keys: List[str] = list(_field(config["video"], "modality_keys"))
        self.state_keys: List[str] = list(_field(config["state"], "modality_keys"))
        self.language_key: str = next(iter(_field(config["language"], "modality_keys")))
        model_action_keys = list(_field(config["action"], "modality_keys"))
        self.action_keys: List[str] = list(action_keys) if action_keys else model_action_keys
        self.action_offsets: List[int] = [int(i) for i in _field(config["action"], "delta_indices")]
        self.action_horizon: int = len(self.action_offsets)
        self._reseed()

    # -- Policy ------------------------------------------------------------

    def reset(self) -> None:
        self._backend.reset()
        self._reseed()

    def _reseed(self) -> None:
        if self._seed is not None:
            try:
                import torch
            except ImportError:  # nothing to seed
                return
            torch.manual_seed(self._seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self._seed)

    def act(self, obs: Observation) -> np.ndarray:
        action, _ = self._backend.get_action(self._model_input(obs))
        # Each value has shape (batch=1, horizon, D).
        chunks = {key: np.asarray(value, dtype=np.float32)[0] for key, value in action.items()}
        if self._transform is not None:
            out = np.asarray(self._transform(chunks, obs), dtype=np.float32)
        else:
            missing = [key for key in self.action_keys if key not in chunks]
            if missing:
                raise SurgKitError(
                    "the model returned no action key {}; it returned {}".format(missing, sorted(chunks))
                )
            out = np.concatenate([chunks[key] for key in self.action_keys], axis=-1)
        if self.spec is not None and out.shape[-1] != self.spec.action.dim:
            raise SurgKitError(
                "GR00T-H produced {}-dimensional actions ({}), but {} takes {} ({}). "
                "Pass action_transform to convert between them.".format(
                    out.shape[-1],
                    "+".join(self.action_keys),
                    self.spec.id,
                    self.spec.action.dim,
                    self.spec.action.control,
                )
            )
        return out

    def close(self) -> None:
        backend, self._backend = self._backend, None
        if isinstance(backend, _ZmqClient):
            backend.close()

    # -- internals ---------------------------------------------------------

    def _model_input(self, obs: Observation) -> Dict[str, Any]:
        images = obs["images"]
        video = {}
        for key in self.video_keys:
            if self._cameras is not None:
                if key not in self._cameras:
                    raise SurgKitError("no camera is mapped to the model's video key {!r}".format(key))
                source = self._cameras[key]
            elif key in images:
                source = key
            elif len(self.video_keys) == 1 and len(images) == 1:
                source = next(iter(images))
            else:
                raise SurgKitError(
                    "the model expects cameras {} but the observation has {}; pass "
                    "cameras={{model key: observation image}}".format(self.video_keys, sorted(images))
                )
            if source not in images:
                raise SurgKitError(
                    "the observation has no image {!r} (has {})".format(source, sorted(images))
                )
            video[key] = images[source][None, None]  # (B=1, T=1, H, W, 3) uint8

        state = {}
        for key in self.state_keys:
            source = self._state.get(key, key) if self._state is not None else key
            state[key] = self._state_value(key, source, obs)[None, None]  # (1, 1, D) float32

        instruction = self._instruction if self._instruction is not None else obs["instruction"]
        return {"video": video, "state": state, "language": {self.language_key: [[instruction]]}}

    @staticmethod
    def _state_value(key: str, source: Any, obs: Observation) -> np.ndarray:
        available = obs["state"]
        if isinstance(source, Mapping) and "zeros" in source:
            return np.zeros(int(source["zeros"]), dtype=np.float32)
        if isinstance(source, Mapping) and "concat" in source:
            parts = [GrootHPolicy._state_value(key, part, obs).reshape(-1) for part in source["concat"]]
            return np.concatenate(parts).astype(np.float32)
        if isinstance(source, (list, tuple)):
            name, start, stop = source
            if name not in available:
                raise SurgKitError("the observation has no state {!r}".format(name))
            return np.asarray(available[name][int(start) : int(stop)], dtype=np.float32)
        if source not in available:
            raise SurgKitError(
                "the model requires the state key {!r}, which the observation lacks (it has {}). "
                "Map it with state={{{!r}: <observation state>}} or {{{!r}: {{'zeros': dim}}}}.".format(
                    key, sorted(available), key, key
                )
            )
        return np.asarray(available[source], dtype=np.float32)
