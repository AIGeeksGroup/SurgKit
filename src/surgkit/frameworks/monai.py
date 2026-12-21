"""Adapter for MONAI, the PyTorch framework for medical imaging.

https://project-monai.github.io -- the adapter runs a *MONAI bundle* (a
packaged network with weights and metadata, as published in the MONAI Model
Zoo) on images coming out of a simulator or a camera.

Three input kinds are handled:

* an RGB frame ``uint8 (H, W, 3)``, for 2-D bundles such as
  ``endoscopic_tool_segmentation``;
* **the path of an image or volume file** (NIfTI, PNG, ...): the bundle's own
  pipeline is applied from loading to inference, and the result is mapped
  back onto the grid of the file.  This is the way to run 3-D bundles such as
  ``spleen_ct_segmentation`` on a scan, because the bundle resamples,
  reorients and windows the volume exactly as in its training;
* a volume array ``(D, H, W)`` (or with a leading channel axis), run with
  sliding-window inference *without* preprocessing: it must already be in the
  orientation, spacing and intensity range the bundle documents.

The result always contains ``"mask"`` (``uint8``, the predicted label per
pixel or voxel, in the input's own shape) and ``"probability"`` (``float32``,
probability of the foreground, i.e. of label 1 for a two-class model, or of
the predicted label otherwise).

A caveat that matters for a study: zoo bundles are trained on clinical data.
Run on simulator renderings they are out of distribution, and their output
there measures the sim-to-real gap of the perception model as much as
anything else.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..errors import SurgKitError
from .base import Perception


class MonaiBundle(Perception):
    """A MONAI bundle as a SurgKit perception model.

    Parameters
    ----------
    bundle:
        Name of a Model Zoo bundle (downloaded on first use) or path of a
        bundle directory.
    bundle_dir:
        Where to keep downloaded bundles; default ``~/.cache/surgkit/monai``.
    source:
        Download source passed to ``monai.bundle.download`` (``None`` uses
        MONAI's default).
    device:
        Torch device; default CUDA if available, else CPU.
    spatial_size:
        Network input size in MONAI's axis order.  Defaults to the bundle
        metadata.  Note that MONAI loads 2-D images as *(width, height)*, so a
        bundle that documents ``[736, 480]`` expects 736 wide by 480 high.
    roi_size, overlap:
        Sliding-window settings for volumes.
    bundle_preprocessing:
        For RGB frames, apply the bundle's own ``preprocessing`` transforms
        (everything after its image loader), so that resizing and intensity
        scaling are exactly what the network was trained with.  If the bundle
        has none, or with ``False``, the frame is resized to ``spatial_size``
        and scaled from 0-255 to the bundle's value range.  Volumes are never
        preprocessed: pass them in the orientation, spacing and intensity
        range the bundle documents.
    """

    def __init__(
        self,
        bundle: str = "endoscopic_tool_segmentation",
        *,
        bundle_dir: Optional[str] = None,
        version: Optional[str] = None,
        source: Optional[str] = None,
        device: Optional[str] = None,
        config_file: str = "configs/inference.json",
        weights: str = "models/model.pt",
        network_key: str = "network_def",
        spatial_size: Optional[Sequence[int]] = None,
        roi_size: Optional[Sequence[int]] = None,
        overlap: float = 0.25,
        bundle_preprocessing: bool = True,
    ) -> None:
        try:
            import monai  # noqa: F401
            import torch
            from monai.bundle import ConfigParser
        except ImportError as exc:
            raise SurgKitError("cannot import MONAI ({}); pip install surgkit[monai]".format(exc)) from None
        self._torch = torch
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._overlap = float(overlap)

        self.bundle_path = self._locate(bundle, bundle_dir, version, source)
        parser = ConfigParser()
        parser.read_config(os.path.join(self.bundle_path, config_file))
        metadata_path = os.path.join(self.bundle_path, "configs", "metadata.json")
        self.metadata: Dict[str, Any] = {}
        if os.path.exists(metadata_path):
            parser.read_meta(metadata_path)
            with open(metadata_path, "r") as handle:
                self.metadata = json.load(handle)
        # Configs refer to the bundle root to find their own files.
        parser["bundle_root"] = self.bundle_path
        network = parser.get_parsed_content(network_key)
        weights_path = os.path.join(self.bundle_path, weights)
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            if isinstance(state, dict) and "model" in state and not _looks_like_state_dict(state):
                state = state["model"]
            network.load_state_dict(state)
        else:
            raise SurgKitError("the bundle has no weights at {}".format(weights_path))
        self._network = network.to(self._device).eval()

        image_format = (
            self.metadata.get("network_data_format", {}).get("inputs", {}).get("image", {})
        )
        declared = image_format.get("spatial_shape")
        self._value_range = image_format.get("value_range") or [0.0, 1.0]
        self._channels = int(image_format.get("num_channels", 3))
        if spatial_size is not None:
            self._spatial_size = [int(n) for n in spatial_size]
        elif declared and all(isinstance(n, int) for n in declared):
            self._spatial_size = [int(n) for n in declared]
        else:
            self._spatial_size = None  # run at the input's own size
        self._roi_size = [int(n) for n in roi_size] if roi_size else self._spatial_size
        self._preprocess = None
        self._file_preprocess = None
        self._inferer = None
        self._image_key = "image"
        if "preprocessing" in parser:
            key = parser.get("image_key", "image")
            self._image_key = key if isinstance(key, str) else "image"
            self._file_preprocess = parser.get_parsed_content("preprocessing")
            if bundle_preprocessing:
                self._preprocess, self._image_key = self._bundle_preprocessing(parser)
        if "inferer" in parser:
            try:
                self._inferer = parser.get_parsed_content("inferer")
            except Exception:  # an inferer that needs more than the config offers
                self._inferer = None

    @staticmethod
    def _bundle_preprocessing(parser: Any):
        """The bundle's preprocessing pipeline without its file-loading step."""
        from monai.transforms import Compose

        compose = parser.get_parsed_content("preprocessing")
        kept = [t for t in compose.transforms if "LoadImage" not in type(t).__name__]
        key = parser.get("image_key", "image")
        return Compose(kept), key if isinstance(key, str) else "image"

    # -- Perception --------------------------------------------------------

    def predict(self, image: Any, **kwargs: Any) -> Dict[str, np.ndarray]:
        if isinstance(image, (str, os.PathLike)):
            return self._predict_file(os.fspath(image))
        array = np.asarray(image)
        if array.ndim == 3 and array.shape[2] == 3 and array.dtype == np.uint8:
            return self._predict_frame(array)
        if array.ndim in (3, 4):
            return self._predict_volume(array)
        raise ValueError(
            "expected an RGB frame uint8 (H, W, 3) or a volume (D, H, W), got shape {} {}".format(
                array.shape, array.dtype
            )
        )

    def close(self) -> None:
        self._network = None

    # -- internals ---------------------------------------------------------

    def _locate(self, bundle: str, bundle_dir: Optional[str], version: Optional[str], source: Optional[str]) -> str:
        if os.path.isdir(bundle):
            return os.path.abspath(bundle)
        from monai.bundle import download

        root = os.path.expanduser(bundle_dir or os.path.join("~", ".cache", "surgkit", "monai"))
        path = os.path.join(root, bundle)
        if not os.path.isdir(os.path.join(path, "configs")):
            os.makedirs(root, exist_ok=True)
            arguments: Dict[str, Any] = {"name": bundle, "bundle_dir": root}
            if version:
                arguments["version"] = version
            if source:
                arguments["source"] = source
            download(**arguments)
        if not os.path.isdir(os.path.join(path, "configs")):
            raise SurgKitError("downloading the bundle {!r} did not produce {}".format(bundle, path))
        return path

    def _scale(self, tensor: Any) -> Any:
        low, high = float(self._value_range[0]), float(self._value_range[1])
        return tensor * (high - low) + low

    def _labels(self, logits: Any):
        """(mask, probability) from network output of shape (1, C, *spatial)."""
        torch = self._torch
        if logits.shape[1] == 1:
            probability = torch.sigmoid(logits[:, 0])
            mask = (probability > 0.5).to(torch.uint8)
        else:
            probabilities = torch.softmax(logits, dim=1)
            mask = probabilities.argmax(dim=1).to(torch.uint8)
            if logits.shape[1] == 2:
                probability = probabilities[:, 1]
            else:
                probability = probabilities.max(dim=1).values
        return mask, probability

    def _predict_frame(self, frame: np.ndarray) -> Dict[str, np.ndarray]:
        torch = self._torch
        functional = torch.nn.functional
        height, width = frame.shape[:2]
        # MONAI's image readers put width first: (C, W, H).  Bundles are trained
        # that way, so the frame is transposed in and the mask transposed back.
        if self._preprocess is not None:
            # What the bundle's image loader would have produced: (W, H, C) floats.
            loaded = np.ascontiguousarray(frame.transpose(1, 0, 2)).astype(np.float32)
            tensor = torch.as_tensor(self._preprocess({self._image_key: loaded})[self._image_key])
            tensor = tensor.float()[None].to(self._device)
        else:
            tensor = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 1, 0))).float() / 255.0
            tensor = self._scale(tensor)[None].to(self._device)
            if self._spatial_size is not None and len(self._spatial_size) == 2:
                tensor = functional.interpolate(
                    tensor, size=tuple(self._spatial_size), mode="bilinear", align_corners=False
                )
        with torch.no_grad():
            logits = self._network(tensor)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        if logits.ndim == 2:  # a classifier: (1, classes)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy().astype(np.float32)
            return {"label": np.array([int(probabilities.argmax())], dtype=np.int64), "scores": probabilities}
        mask, probability = self._labels(logits)
        mask = functional.interpolate(mask[None].float(), size=(width, height), mode="nearest")[0, 0]
        probability = functional.interpolate(
            probability[None], size=(width, height), mode="bilinear", align_corners=False
        )[0, 0]
        return {
            "mask": mask.cpu().numpy().astype(np.uint8).T.copy(),
            "probability": probability.cpu().numpy().astype(np.float32).T.copy(),
        }

    def _predict_file(self, path: str) -> Dict[str, np.ndarray]:
        """Run the bundle's own pipeline on a file and undo its resampling."""
        torch = self._torch
        from monai.data import MetaTensor
        from monai.inferers import sliding_window_inference
        from monai.transforms import Invertd

        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.exists(path):
            raise SurgKitError("no such image file: {}".format(path))
        if self._file_preprocess is None:
            raise SurgKitError(
                "the bundle defines no preprocessing, so it cannot be run on a file; "
                "load the image yourself and pass an array"
            )
        data = self._file_preprocess({self._image_key: path})
        image = data[self._image_key]
        tensor = torch.as_tensor(image).float()[None].to(self._device)
        with torch.no_grad():
            if self._inferer is not None:
                logits = self._inferer(inputs=tensor, network=self._network)
            elif tensor.ndim == 5:
                roi = self._roi_size or list(tensor.shape[2:])
                logits = sliding_window_inference(
                    tensor, roi_size=roi, sw_batch_size=1, predictor=self._network, overlap=self._overlap
                )
            else:
                logits = self._network(tensor)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        if logits.ndim == 2:  # a classifier: (1, classes)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy().astype(np.float32)
            return {"label": np.array([int(probabilities.argmax())], dtype=np.int64), "scores": probabilities}
        mask, probability = self._labels(logits)
        out: Dict[str, np.ndarray] = {}
        for name, value, nearest, dtype in (
            ("mask", mask.float(), True, np.uint8),
            ("probability", probability.float(), False, np.float32),
        ):
            item = dict(data)
            item["pred"] = MetaTensor(
                value.cpu(), meta=dict(image.meta), applied_operations=list(image.applied_operations)
            )
            inverse = Invertd(
                keys="pred",
                transform=self._file_preprocess,
                orig_keys=self._image_key,
                nearest_interp=nearest,
                to_tensor=True,
            )
            restored = np.asarray(inverse(item)["pred"])[0]
            if restored.ndim == 2:  # MONAI reads 2-D images as (W, H)
                restored = restored.T
            out[name] = np.ascontiguousarray(np.rint(restored) if nearest else restored).astype(dtype)
        return out

    def _predict_volume(self, volume: np.ndarray) -> Dict[str, np.ndarray]:
        torch = self._torch
        from monai.inferers import sliding_window_inference

        data = volume.astype(np.float32)
        if data.ndim == 3:
            data = data[None]  # add the channel axis
        tensor = torch.from_numpy(np.ascontiguousarray(data))[None].to(self._device)
        roi = self._roi_size or list(tensor.shape[2:])
        with torch.no_grad():
            logits = sliding_window_inference(
                tensor, roi_size=roi, sw_batch_size=1, predictor=self._network, overlap=self._overlap
            )
        mask, probability = self._labels(logits)
        return {
            "mask": mask[0].cpu().numpy().astype(np.uint8),
            "probability": probability[0].cpu().numpy().astype(np.float32),
        }


def _looks_like_state_dict(state: Dict[str, Any]) -> bool:
    return all(hasattr(value, "shape") for value in state.values())
