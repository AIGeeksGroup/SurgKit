"""Adapter for Cosmos-H-Surgical-Simulator, NVIDIA's action-conditioned
surgical video world model.

https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator -- written
against upstream commit ``33ddd5e`` (2026-12-11).  The model is a
Cosmos-Predict2.5 (2B) fine-tune that, given one camera frame and twelve
future actions, generates the next twelve frames (at an effective 10 fps).

The adapter wraps upstream's ``ActionVideo2WorldInference`` pipeline, keeps
the model loaded between calls, and rolls it out autoregressively over action
sequences of any multiple of twelve.

What it cannot do for you: **the model does not take raw kinematics.**  Its
actions are a 44-dimensional vector in which each embodiment occupies the
leading dimensions (20 for a two-arm dVRK: per arm xyz and 6-D rotation
relative to the pose at the start of the window, plus an absolute gripper
value), z-score normalised with the statistics file of the dataset the
embodiment was trained on (``meta/stats_cosmos.json``), and zero padded.
Producing that vector from a simulator's commands is embodiment specific;
pass a function as ``action_encoder`` or normalised actions directly.
Upstream's own way to build correct actions is its dataset loader; see
``docs/foundation_models.md``.

Operational notes (from upstream's docs): the pipeline must be created with
the repository root as working directory; besides the 4.3 GB checkpoint it
downloads about 37 GB of auxiliary Cosmos weights on first use.  The
checkpoint itself is public under the NVIDIA Open Model License; upstream's
instructions have you log in to Hugging Face first, which the auxiliary
weights may need.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Optional, Union

import numpy as np

from ..errors import SurgKitError
from ..registry import resolve
from .base import WorldModel

DEFAULT_EXPERIMENT = "cosmos_predict2p5_2B_action_conditioned_open_h-fixed_13frame_8nodes_release_oss"
#: Width of the model's action vector; narrower actions are zero padded.
ACTION_DIM = 44
#: Actions consumed, and frames generated, per call of the underlying model.
CHUNK = 12
#: Frame size (height, width) the released checkpoint was trained on.
FRAME_SIZE = (288, 512)

ActionEncoder = Callable[[np.ndarray], np.ndarray]


def resize_frame(frame: np.ndarray, size=FRAME_SIZE) -> np.ndarray:
    """Resize an RGB uint8 frame to ``(height, width)`` with bilinear sampling (NumPy only)."""
    frame = np.asarray(frame)
    height, width = size
    if frame.shape[0] == height and frame.shape[1] == width:
        return np.ascontiguousarray(frame)
    ys = (np.arange(height) + 0.5) * frame.shape[0] / height - 0.5
    xs = (np.arange(width) + 0.5) * frame.shape[1] / width - 0.5
    ys = np.clip(ys, 0, frame.shape[0] - 1)
    xs = np.clip(xs, 0, frame.shape[1] - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, frame.shape[0] - 1)
    x1 = np.minimum(x0 + 1, frame.shape[1] - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    data = frame.astype(np.float32)
    top = data[y0][:, x0] * (1 - wx) + data[y0][:, x1] * wx
    bottom = data[y1][:, x0] * (1 - wx) + data[y1][:, x1] * wx
    return np.clip(top * (1 - wy) + bottom * wy + 0.5, 0, 255).astype(np.uint8)


class CosmosHSimulator(WorldModel):
    """Cosmos-H-Surgical-Simulator as a SurgKit world model.

    Parameters
    ----------
    repo_dir:
        Root of the cloned Cosmos-H-Surgical-Simulator repository.
    checkpoint:
        Path of ``model_ema_bf16.safetensors`` (absolute, or relative to
        ``repo_dir``).
    action_encoder:
        ``fn(actions (T, D)) -> (T, <=44)`` turning the caller's actions into
        the model's normalised action vectors; a function or its
        ``"module:function"`` path.  Without it, actions are used as given.
    guidance:
        Classifier-free guidance scale.  Upstream's scripts use 0; note that
        the pipeline's own default is 3.
    """

    frames_per_action = 1.0
    actions_per_call = CHUNK

    def __init__(
        self,
        repo_dir: str,
        checkpoint: str = (
            "checkpoints/Cosmos-H-Surgical-Simulator/checkpoints/"
            "iter_000012000-v2/model_ema_bf16.safetensors"
        ),
        *,
        experiment: str = DEFAULT_EXPERIMENT,
        action_encoder: Union[str, ActionEncoder, None] = None,
        guidance: float = 0.0,
        context_parallel_size: int = 1,
    ) -> None:
        repo_dir = os.path.abspath(os.path.expanduser(repo_dir))
        if not os.path.isdir(os.path.join(repo_dir, "cosmos_predict2")):
            raise SurgKitError(
                "{} is not a Cosmos-H-Surgical-Simulator checkout (no cosmos_predict2/)".format(repo_dir)
            )
        if isinstance(action_encoder, str):
            action_encoder = resolve(action_encoder)
        self._encode = action_encoder
        self._guidance = guidance
        # The pipeline resolves its config from a path relative to the working
        # directory, so the process has to be inside the repository; upstream
        # runs everything from there with PYTHONPATH=. as well.
        os.chdir(repo_dir)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        try:
            import torch
            from cosmos_predict2._src.predict2.action.inference.inference_pipeline import (
                ActionVideo2WorldInference,
            )
        except ImportError as exc:
            raise SurgKitError(
                "cannot import the Cosmos-H pipeline ({}); run this in its environment".format(exc)
            ) from None
        torch.set_grad_enabled(False)  # as upstream's scripts do; decoding is not wrapped in no_grad
        self._pipeline = ActionVideo2WorldInference(
            experiment, checkpoint, "credentials/s3_checkpoint.secret", context_parallel_size
        )

    def generate(self, frames, actions, *, prompt=None, seed=None):
        """Generate ``len(actions)`` frames following the last frame of ``frames``.

        ``len(actions)`` must be a multiple of 12.  ``prompt`` is ignored: the
        model is not text conditioned.  Chunk ``i`` uses ``seed + i``.
        """
        frames = np.asarray(frames)
        if frames.ndim == 3:
            frames = frames[None]
        if frames.ndim != 4 or frames.shape[0] < 1:
            raise ValueError("frames must have shape (T0, H, W, 3)")
        encoded = prepare_actions(actions, self._encode)
        current = resize_frame(frames[-1])
        base_seed = 0 if seed is None else int(seed)
        out = []
        for index in range(encoded.shape[0] // CHUNK):
            chunk = encoded[index * CHUNK : (index + 1) * CHUNK]
            current, video = self._pipeline.step_inference(
                img_array=current,
                action=chunk,
                guidance=self._guidance,
                seed=base_seed + index,
                num_latent_conditional_frames=1,
            )
            out.append(np.asarray(video)[1:])  # frame 0 is the reconstructed context frame
        return np.concatenate(out, axis=0).astype(np.uint8)

    def close(self) -> None:
        pipeline, self._pipeline = getattr(self, "_pipeline", None), None
        if pipeline is not None:
            pipeline.cleanup()


def prepare_actions(actions: Any, encoder: Optional[ActionEncoder] = None) -> np.ndarray:
    """Encode, validate and zero pad actions to ``(T, 44)`` with ``T`` a multiple of 12."""
    array = np.asarray(actions, dtype=np.float32)
    if encoder is not None:
        array = np.asarray(encoder(array), dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("actions must have shape (T, D), got {}".format(array.shape))
    steps, dim = array.shape
    if steps == 0 or steps % CHUNK != 0:
        raise ValueError(
            "the model consumes actions in chunks of {}; got {} actions".format(CHUNK, steps)
        )
    if dim > ACTION_DIM:
        raise ValueError("actions have {} dimensions, the model takes at most {}".format(dim, ACTION_DIM))
    if dim < ACTION_DIM:
        array = np.pad(array, [(0, 0), (0, ACTION_DIM - dim)])
    return array


def zscore_encoder(mean: Any, std: Any, eps: float = 1e-8) -> ActionEncoder:
    """An ``action_encoder`` that applies ``(x - mean) / std``, the model's normalisation.

    ``mean`` and ``std`` come from the ``meta/stats_cosmos.json`` of the
    dataset whose embodiment you are imitating.  The actions passed in must
    already be in that embodiment's relative representation.
    """
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)

    def encode(actions: np.ndarray) -> np.ndarray:
        return (np.asarray(actions, dtype=np.float32) - mean) / np.maximum(std, eps)

    return encode
