"""Helpers shared by the adapters of volumetric medical-imaging models.

Those models read volume *files*: a NIfTI file carries the voxel spacing and
orientation the model needs to resample the scan.  Adapters therefore accept a
path, and for an array they write a temporary NIfTI file with the spacing the
caller states.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ..errors import SurgKitError

VOLUME_SUFFIXES = (".nii", ".nii.gz", ".nrrd", ".mha", ".mhd", ".dcm")


def is_path(image: Any) -> bool:
    return isinstance(image, (str, os.PathLike))


def volume_file(
    image: Any, spacing: Optional[Sequence[float]], directory: str, *, what: str = "volume"
) -> Tuple[str, bool]:
    """Return ``(path, written)``: the file to give the model for ``image``.

    A path is checked and returned as it is.  An array ``(X, Y, Z)`` is written
    to ``directory`` as NIfTI with ``spacing`` (millimetres per voxel along
    each axis) on the diagonal of its affine; ``spacing`` is then required,
    because guessing it would silently change what the model sees.
    """
    if is_path(image):
        path = os.path.abspath(os.path.expanduser(os.fspath(image)))
        if not os.path.exists(path):
            raise SurgKitError("no such {} file: {}".format(what, path))
        return path, False
    array = np.asarray(image)
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3:
        raise ValueError(
            "expected the path of a {} file or an array (X, Y, Z), got shape {}".format(what, array.shape)
        )
    if spacing is None:
        raise SurgKitError(
            "an array carries no voxel size: pass spacing=(dx, dy, dz) in millimetres, "
            "or give the path of the volume file instead"
        )
    if len(spacing) != 3:
        raise ValueError("spacing must have three entries, got {!r}".format(spacing))
    try:
        import nibabel
    except ImportError:
        raise SurgKitError("passing a volume as an array needs nibabel (pip install nibabel)") from None
    affine = np.diag([float(spacing[0]), float(spacing[1]), float(spacing[2]), 1.0])
    handle, path = tempfile.mkstemp(suffix=".nii.gz", prefix="surgkit-", dir=directory)
    os.close(handle)
    data = array if array.dtype.kind == "f" else array.astype(np.int16 if array.dtype.kind in "iu" else np.float32)
    nibabel.save(nibabel.Nifti1Image(np.asarray(data), affine), path)
    return path, True


def pick_device(torch: Any, device: Optional[str]) -> Any:
    return torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
