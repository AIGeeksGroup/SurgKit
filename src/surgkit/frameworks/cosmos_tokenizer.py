"""Adapter for Cosmos-Tokenizer-Surg, NVIDIA's neural tokenizer for surgical video.

https://huggingface.co/nvidia/Cosmos-Tokenizer-Surg -- a 12.6 M-parameter
frame autoencoder with a discrete bottleneck, distilled from the Wan 2.1 VAE
and trained on laparoscopic video.  It turns one RGB frame into a grid of
integer tokens, two per 8 x 8 pixel block, and back.  The release contains
three ONNX graphs (encoder, quantizer, decoder) for each of three fixed input
sizes:

==========  ===============  ===============  ==============
resolution  encoder input    decoder output   token grid
==========  ===============  ===============  ==============
``540p``    540 x 960        536 x 960        67 x 120 x 2
``720p``    720 x 1280       720 x 1280       90 x 160 x 2
``1080p``   1080 x 1920      1080 x 1920      135 x 240 x 2
==========  ===============  ===============  ==============

(The 540p decoder returns the top 536 rows of its input; the adapter repeats
the last row to fill the frame.)

The adapter needs only ``onnxruntime`` and runs on the CPU.  Frames of other
sizes are resized to the chosen resolution, so the reconstruction error it
reports includes that resampling.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..errors import SurgKitError
from ..models import ensure_local
from .base import ImageInput, Perception
from .cosmos_h import resize_frame

#: Encoder input size (height, width) per released resolution.
RESOLUTIONS: Dict[str, Tuple[int, int]] = {
    "540p": (540, 960),
    "720p": (720, 1280),
    "1080p": (1080, 1920),
}
_PARTS = ("encoder", "quantizer", "decoder")


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB between two uint8 images of the same shape."""
    error = np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2)
    return float("inf") if error == 0 else float(10.0 * np.log10(255.0**2 / error))


class SurgTokenizer(Perception):
    """Cosmos-Tokenizer-Surg as a SurgKit perception model.

    Parameters
    ----------
    model:
        Hugging Face id (downloaded on first use) or a checkpoint directory.
    resolution:
        ``"540p"``, ``"720p"``, ``"1080p"``, or ``"auto"`` to use, for each
        frame, the resolution whose height is closest to the frame's.
    providers:
        ONNX Runtime execution providers; default: what the installed
        ``onnxruntime`` offers, GPU first.
    """

    def __init__(
        self,
        model: str = "nvidia/Cosmos-Tokenizer-Surg",
        *,
        resolution: str = "auto",
        providers: Optional[Sequence[str]] = None,
        models_dir: Optional[str] = None,
    ) -> None:
        if resolution != "auto" and resolution not in RESOLUTIONS:
            raise ValueError(
                "resolution must be 'auto' or one of {}, got {!r}".format(sorted(RESOLUTIONS), resolution)
            )
        try:
            import onnxruntime
        except ImportError:
            raise SurgKitError("Cosmos-Tokenizer-Surg needs onnxruntime (pip install onnxruntime)") from None
        self._ort = onnxruntime
        self.resolution = resolution
        self.model_dir = ensure_local(model, root=models_dir)
        if not any(os.path.isdir(os.path.join(self.model_dir, name)) for name in RESOLUTIONS):
            raise SurgKitError(
                "{} is not a Cosmos-Tokenizer-Surg checkpoint (no 540p/, 720p/ or 1080p/)".format(self.model_dir)
            )
        available = onnxruntime.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self._providers = list(providers) if providers else preferred
        self._sessions: Dict[str, Dict[str, Any]] = {}

    # -- Perception --------------------------------------------------------

    def predict(self, image: ImageInput, **kwargs: Any) -> Dict[str, np.ndarray]:
        """Tokenize a frame and decode it again, or decode a grid of tokens.

        Given a frame (``uint8 (H, W, 3)`` or an image file), returns
        ``"tokens"`` (``int32 (h, w, 2)``), ``"reconstruction"`` (``uint8``,
        same shape as the frame) and ``"psnr"`` (one ``float32``: the
        reconstruction against the frame, in dB).  ``reconstruct=False``
        returns the tokens only; ``resolution=`` overrides the adapter's
        setting for this call.

        Given tokens (an integer array ``(h, w, 2)``), returns
        ``"reconstruction"`` at the resolution the tokens belong to, or
        resized to ``size=(height, width)``.

        This one method does everything so that the tokenizer is fully usable
        through a worker process; in-process, :meth:`encode` and
        :meth:`decode` say the same more directly.
        """
        resolution = kwargs.pop("resolution", None)
        reconstruct = bool(kwargs.pop("reconstruct", True))
        size = kwargs.pop("size", None)
        if kwargs:
            raise TypeError("unexpected arguments: {}".format(", ".join(sorted(kwargs))))
        if _is_tokens(image):
            return {"reconstruction": self.decode(image, size=tuple(size) if size else None)}
        frame = self._frame(image)
        resolution = resolution or self._choose(frame)
        tokens = self.encode(frame, resolution=resolution)
        if not reconstruct:
            return {"tokens": tokens}
        reconstruction = self.decode(tokens, size=frame.shape[:2])
        return {
            "tokens": tokens,
            "reconstruction": reconstruction,
            "psnr": np.array([psnr(frame, reconstruction)], dtype=np.float32),
        }

    def encode(self, image: ImageInput, *, resolution: Optional[str] = None) -> np.ndarray:
        """Frame ``uint8 (H, W, 3)`` -> tokens ``int32 (h, w, 2)``."""
        frame = self._frame(image)
        resolution = resolution or self._choose(frame)
        session = self._session(resolution)
        resized = resize_frame(frame, RESOLUTIONS[resolution])
        tensor = (resized.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        latent = _run(session["encoder"], np.ascontiguousarray(tensor))
        return _run(session["quantizer"], latent)[0].astype(np.int32)

    def decode(self, tokens: np.ndarray, *, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Tokens ``(h, w, 2)`` -> frame ``uint8`` at the resolution's input size.

        ``size=(height, width)`` resizes the result.  The 540p decoder returns
        the top 536 of the 540 rows it was given; the last row is repeated to
        fill the frame, so that pixels stay where they were.
        """
        tokens = np.asarray(tokens)
        resolution = self._resolution_of(tokens)
        output = _run(self._session(resolution)["decoder"], tokens.astype(np.int32)[None])[0]
        frame = np.clip((output.transpose(1, 2, 0) + 1.0) * 127.5 + 0.5, 0, 255).astype(np.uint8)
        missing = RESOLUTIONS[resolution][0] - frame.shape[0]
        if missing > 0:
            frame = np.concatenate([frame, np.repeat(frame[-1:], missing, axis=0)], axis=0)
        return resize_frame(frame, size) if size is not None else np.ascontiguousarray(frame)

    def close(self) -> None:
        self._sessions = {}

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _frame(image: ImageInput) -> np.ndarray:
        if isinstance(image, (str, os.PathLike)):
            try:
                from PIL import Image
            except ImportError:
                raise SurgKitError("reading an image file needs Pillow (pip install pillow)") from None
            return np.asarray(Image.open(image).convert("RGB"))
        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(
                "expected an RGB frame uint8 (H, W, 3), got shape {} {}".format(frame.shape, frame.dtype)
            )
        return frame

    def _choose(self, frame: np.ndarray) -> str:
        if self.resolution != "auto":
            return self.resolution
        return min(RESOLUTIONS, key=lambda name: abs(RESOLUTIONS[name][0] - frame.shape[0]))

    @staticmethod
    def _resolution_of(tokens: np.ndarray) -> str:
        for name, (height, width) in RESOLUTIONS.items():
            if tokens.shape == (height // 8, width // 8, 2):
                return name
        raise ValueError(
            "tokens of shape {} belong to none of the released resolutions; expected one of {}".format(
                tokens.shape, [(h // 8, w // 8, 2) for h, w in RESOLUTIONS.values()]
            )
        )

    def _session(self, resolution: str) -> Dict[str, Any]:
        if resolution not in RESOLUTIONS:
            raise ValueError("unknown resolution {!r}".format(resolution))
        if resolution not in self._sessions:
            directory = os.path.join(self.model_dir, resolution)
            loaded = {}
            for part in _PARTS:
                matches = (
                    [n for n in sorted(os.listdir(directory)) if n.startswith(part) and n.endswith(".onnx")]
                    if os.path.isdir(directory)
                    else []
                )
                if not matches:
                    raise SurgKitError("no {} graph for {} in {}".format(part, resolution, directory))
                loaded[part] = self._ort.InferenceSession(
                    os.path.join(directory, matches[0]), providers=self._providers
                )
            self._sessions[resolution] = loaded
        return self._sessions[resolution]


def _is_tokens(value: Any) -> bool:
    if isinstance(value, (str, os.PathLike)):
        return False
    array = np.asarray(value)
    return array.ndim == 3 and array.shape[2] == 2 and array.dtype.kind in "iu"


def _run(session: Any, array: np.ndarray) -> np.ndarray:
    return session.run(None, {session.get_inputs()[0].name: array})[0]
