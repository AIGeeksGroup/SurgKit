"""Adapter for NVIDIA's NV-Segment models (VISTA3D): promptable 3-D segmentation.

* ``nvidia/NV-Segment-CT`` -- CT, 132 anatomical structures and lesions;
* ``nvidia/NV-Segment-CTMR`` -- CT and MRI, body and brain.

Both checkpoints ship their own inference pipeline as Python files next to the
weights (``hugging_face_pipeline.py``, ``vista3d_pipeline.py``, ...).  This
adapter imports that pipeline from the checkpoint directory and gives it
SurgKit's :class:`~surgkit.frameworks.base.Perception` interface.  Two things
follow, and you should know both:

* **loading a checkpoint executes the Python code inside it**, as
  ``trust_remote_code=True`` does in transformers.  Only load checkpoints you
  trust;
* the two checkpoints ship modules with the same names, so one process can
  hold one of them.  Give each its own worker (which is what ``surgkit.load``
  does when the framework has a ``python`` configured).

Requirements, measured with NV-Segment-CT: ``monai>=1.5``, ``torch``,
``transformers`` **4.x** (with 5.x loading fails), ``nibabel``.  One class on
a 512 x 512 x 55 CT takes about 7 s and 3 GB of GPU memory on an L4.

>>> seg = surgkit.load("nvidia/NV-Segment-CT")
>>> out = seg.predict("spleen_10.nii.gz", labels=["spleen"])
>>> out["mask"].shape, sorted(set(out["mask"].ravel()))
((512, 512, 55), [0, 3])
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from ..errors import SurgKitError
from ..models import ensure_local
from . import _volumes
from .base import ImageInput, Perception

MODALITIES = ("CT_BODY", "MRI_BODY", "MRI_BRAIN")
_NOT_EVALUATED = 255
_PIPELINE_MODULES = (
    "hugging_face_pipeline",
    "vista3d_config",
    "vista3d_model",
    "vista3d_pipeline",
    "scripts",
)


class NVSegment(Perception):
    """An NV-Segment (VISTA3D) checkpoint as a SurgKit perception model.

    Parameters
    ----------
    model:
        Hugging Face id (downloaded on first use to the models directory, see
        :func:`surgkit.models.models_root`) or the path of a checkpoint
        directory.
    device:
        Torch device; default the first GPU if there is one, else the CPU.
    pipeline_kwargs:
        Passed to the checkpoint's pipeline at construction, for example
        ``roi_size``, ``overlap``, ``resample_spacing``.
    """

    def __init__(
        self,
        model: str = "nvidia/NV-Segment-CT",
        *,
        device: Optional[str] = None,
        models_dir: Optional[str] = None,
        **pipeline_kwargs: Any,
    ) -> None:
        self.model_dir = ensure_local(model, root=models_dir)
        weights = os.path.join(self.model_dir, "vista3d_pretrained_model")
        if not os.path.isfile(os.path.join(self.model_dir, "hugging_face_pipeline.py")) or not os.path.isdir(weights):
            raise SurgKitError(
                "{} is not an NV-Segment checkpoint (no hugging_face_pipeline.py or "
                "vista3d_pretrained_model/)".format(self.model_dir)
            )
        try:
            import torch
        except ImportError as exc:
            raise SurgKitError("NV-Segment needs PyTorch and MONAI ({})".format(exc)) from None
        self._torch = torch
        self._device = _volumes.pick_device(torch, device)
        helper = self._import_pipeline()
        try:
            self._pipeline = helper("vista3d").init_pipeline(weights, device=self._device, **pipeline_kwargs)
        except AttributeError as exc:
            if "all_tied_weights_keys" in str(exc):
                raise SurgKitError(
                    "the NV-Segment pipeline does not load under this transformers version; "
                    "it is known to work with transformers 4.50 (pip install 'transformers<5')"
                ) from None
            raise
        self._patch_point_transform()
        self.label_names: Dict[int, str] = self._read_labels()
        self._ids = {name.lower(): index for index, name in self.label_names.items()}
        self._scratch = tempfile.mkdtemp(prefix="surgkit-nvsegment-")

    # -- Perception --------------------------------------------------------

    def predict(
        self,
        image: ImageInput,
        *,
        labels: Optional[Sequence[Union[int, str]]] = None,
        points: Optional[Sequence[Sequence[float]]] = None,
        point_labels: Optional[Sequence[int]] = None,
        modality: Optional[str] = None,
        spacing: Optional[Sequence[float]] = None,
        save_to: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, np.ndarray]:
        """Segment one volume.

        ``image`` is the path of a volume file (NIfTI), or an array
        ``(X, Y, Z)`` together with ``spacing`` in millimetres.

        What to segment is said in one of three ways:

        * ``labels`` -- class ids or names (``[3]`` or ``["spleen"]``; see
          :attr:`label_names`);
        * ``points`` with ``point_labels`` -- clicks in voxel coordinates,
          1 for foreground and 0 for background, for a single object; with one
          entry in ``labels`` the click refines that class;
        * ``modality`` -- NV-Segment-CTMR only: every structure the model
          knows for ``CT_BODY``, ``MRI_BODY`` or ``MRI_BRAIN``.

        With none of them the checkpoint segments its full default set of
        classes, which takes much longer.

        Returns ``{"mask": uint8 (X, Y, Z)}`` on the grid of the input: 0 for
        background, otherwise the class id (1 for an object given by clicks
        alone).  A click is evaluated only in a window around it; the rest of
        the volume is reported as background.  ``save_to`` also writes the
        mask as NIfTI with the input's geometry.
        """
        if kwargs:
            raise TypeError("unexpected arguments: {}".format(", ".join(sorted(kwargs))))
        path, temporary = _volumes.volume_file(image, spacing, self._scratch)
        request: Dict[str, Any] = {"image": path}
        if labels is not None:
            request["label_prompt"] = [self._label_id(item) for item in labels]
        if points is not None:
            if point_labels is None:
                point_labels = [1] * len(points)
            request["points"] = [[float(v) for v in point] for point in points]
            request["point_labels"] = [int(v) for v in point_labels]
        if modality is not None:
            if modality not in MODALITIES:
                raise ValueError("modality must be one of {}, got {!r}".format(MODALITIES, modality))
            request["modality"] = modality
        try:
            with self._torch.no_grad():
                result = self._pipeline([request], save_output=False)
        finally:
            if temporary:
                os.remove(path)
        item = result[0]
        while isinstance(item, (list, tuple)):
            item = item[0]
        prediction = item["pred"]
        mask = prediction.detach().cpu().numpy()
        if mask.ndim == 4:
            mask = mask[0]
        mask = np.rint(mask).astype(np.uint8)
        # The pipeline marks voxels it did not evaluate (outside the window
        # around a click) with 255; for a caller they are background.
        mask[mask == _NOT_EVALUATED] = 0
        if save_to:
            self._save(mask, prediction, save_to)
        return {"mask": mask}

    def close(self) -> None:
        self._pipeline = None
        scratch, self._scratch = getattr(self, "_scratch", None), None
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)

    # -- internals ---------------------------------------------------------

    def _import_pipeline(self) -> Any:
        """Import the pipeline helper that ships inside the checkpoint directory."""
        loaded = sys.modules.get("hugging_face_pipeline")
        if loaded is not None:
            origin = os.path.dirname(os.path.abspath(getattr(loaded, "__file__", "") or ""))
            if origin != self.model_dir:
                raise SurgKitError(
                    "this process already holds the NV-Segment pipeline of {}; the checkpoints "
                    "ship modules of the same names, so load {} in a process of its own".format(
                        origin, self.model_dir
                    )
                )
        if self.model_dir not in sys.path:
            sys.path.insert(0, self.model_dir)
        try:
            from hugging_face_pipeline import HuggingFacePipelineHelper
        except ImportError as exc:
            for name in _PIPELINE_MODULES:
                sys.modules.pop(name, None)
            raise SurgKitError(
                "cannot import the NV-Segment pipeline ({}); it needs monai>=1.5, torch, "
                "transformers 4.x and nibabel".format(exc)
            ) from None
        return HuggingFacePipelineHelper

    def _patch_point_transform(self) -> None:
        """Make the checkpoint's click prompts work with current PyTorch.

        The pipeline maps clicks into the resampled volume with NumPy and then
        calls ``torch.from_numpy`` on the result.  With recent PyTorch the
        affine it computes comes back as a tensor (``np.linalg.inv`` on a
        tensor is wrapped back into one), the product is a tensor too, and
        ``from_numpy`` rejects it.  Doing the same arithmetic on arrays gives
        the same numbers and the type the pipeline expects.
        """
        original = getattr(self._pipeline, "transform_points", None)
        if original is None:
            return

        def transform_points(point: Any, affine: Any) -> np.ndarray:
            return np.asarray(
                original(np.asarray(point, dtype=np.float64), np.asarray(affine, dtype=np.float64))
            )

        self._pipeline.transform_points = transform_points

    def _read_labels(self) -> Dict[int, str]:
        path = os.path.join(self.model_dir, "metadata.json")
        try:
            with open(path) as handle:
                names = json.load(handle)["network_data_format"]["outputs"]["pred"]["channel_def"]
        except (OSError, KeyError, ValueError):
            return {}
        return {int(index): str(name) for index, name in names.items() if int(index) != 0}

    def _label_id(self, label: Union[int, str]) -> int:
        if isinstance(label, (int, np.integer)):
            return int(label)
        key = str(label).strip().lower()
        if key.isdigit():
            return int(key)
        if key not in self._ids:
            close: List[str] = [name for name in self._ids if key in name][:6]
            raise SurgKitError(
                "the checkpoint has no class named {!r}{}".format(
                    label, "; did you mean: {}".format(", ".join(close)) if close else "; see label_names"
                )
            )
        return self._ids[key]

    @staticmethod
    def _save(mask: np.ndarray, prediction: Any, path: str) -> None:
        import nibabel

        affine = getattr(prediction, "affine", None)
        affine = np.eye(4) if affine is None else np.asarray(affine.detach().cpu().numpy(), dtype=np.float64)
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        nibabel.save(nibabel.Nifti1Image(mask, affine), path)
