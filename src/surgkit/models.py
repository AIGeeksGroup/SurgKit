"""The catalogue of released checkpoints SurgKit knows about.

It covers every model NVIDIA publishes for medical technology on Hugging Face:
the `MedTech Open Models <https://huggingface.co/collections/nvidia/medtech-open-models>`_
collection and the official ``nvidia/`` models trained on
`Open-H <https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment>`_.

Each entry says what the model does, under which licence it is released, how
large it is, and, most importantly, how far SurgKit's support goes
(:attr:`ModelEntry.status`):

``verified``
    SurgKit has an adapter and it has been run against the released weights.
``adapter``
    SurgKit has an adapter written against the model's code and card; it has
    not been run against the released weights.
``upstream``
    No adapter.  The entry records the upstream repository and entry point;
    SurgKit can download the weights and nothing more.

A model with an adapter is loaded by its Hugging Face id::

    seg = surgkit.load("nvidia/NV-Segment-CT")        # same as surgkit.load("nv-segment", model=...)
    out = seg.predict("scan.nii.gz", labels=["spleen"])

The catalogue is a snapshot (see :data:`SNAPSHOT`); licences and files are the
publisher's to change, so read the model card before relying on them.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import config as _config
from .errors import SurgKitError, UnknownIdError

#: Date the model cards were read.
SNAPSHOT = "2026-12-20"

STATUSES = ("verified", "adapter", "upstream")


@dataclass(frozen=True)
class ModelEntry:
    #: Hugging Face repository id.
    id: str
    #: What the model does, in two or three words.
    task: str
    summary: str
    #: Name of the SurgKit framework whose adapter runs it, or ``""``.
    framework: str = ""
    #: Arguments :func:`surgkit.load` passes to that adapter for this model.
    kwargs: Dict[str, Any] = field(default_factory=dict)
    license: str = ""
    #: Whether the licence permits commercial use, as the card states it.
    commercial: Optional[bool] = None
    size_gb: float = 0.0
    #: Upstream code repository; empty if none is published.
    code: str = ""
    #: How upstream runs inference, in a line.
    run: str = ""
    hardware: str = ""
    #: Tagged on Hugging Face as trained on Open-H.
    open_h: bool = False
    status: str = "upstream"
    #: What has and has not been checked, and anything a user must know first.
    notes: str = ""

    @property
    def name(self) -> str:
        return self.id.split("/", 1)[-1]

    @property
    def url(self) -> str:
        return "https://huggingface.co/" + self.id

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["name"] = self.name
        out["url"] = self.url
        return out


_OPEN_MODEL = "NVIDIA Open Model License"
_NON_COMMERCIAL = "NVIDIA OneWay Non-Commercial License (academic research only)"

MODELS: Tuple[ModelEntry, ...] = (
    # -- robot policies ----------------------------------------------------
    ModelEntry(
        id="nvidia/GR00T-H-N1.7",
        task="robot policy",
        summary="Vision-language-action model for surgical robots (GR00T N1.7, Cosmos-Reason2-2B backbone).",
        framework="groot-h",
        kwargs={"model_path": "nvidia/GR00T-H-N1.7"},
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=6.5,
        code="https://github.com/NVIDIA-Medtech/GR00T-H",
        run="python gr00t/eval/run_gr00t_server.py --model-path nvidia/GR00T-H-N1.7 --embodiment-tag <TAG>",
        hardware="one GPU; the card names no minimum (5.6 GB used on an L4)",
        open_h=True,
        status="verified",
        notes=(
            "Trained on a 601 h subset of Open-H (58 datasets, 7 robot platforms; ultrasound, "
            "endoscopy and simulation excluded). A checkpoint acts only as an embodiment it was "
            "trained on: pass embodiment_tag. Loading it also fetches the backbone "
            "nvidia/Cosmos-Reason2-2B, which is gated: accept its terms on Hugging Face and set "
            "HF_TOKEN first. Run open loop on Open-H Hamlyn episodes with the embodiment "
            "hamlyn_dvrk_30hz (5.6 GB GPU memory, 0.16 s per 50-action chunk on an L4)."
        ),
    ),
    ModelEntry(
        id="nvidia/GR00T-H",
        task="robot policy",
        summary="The earlier GR00T-H release, built on GR00T N1.6 (3B).",
        framework="groot-h",
        kwargs={"model_path": "nvidia/GR00T-H"},
        license=_NON_COMMERCIAL,
        commercial=False,
        size_gb=6.6,
        code="https://github.com/NVIDIA-Medtech/GR00T-H/tree/GR00T-H-N1.6",
        run="as GR00T-H-N1.7, from the repository branch GR00T-H-N1.6",
        hardware="one GPU; the card names no minimum",
        open_h=True,
        status="adapter",
        notes=(
            "Needs the GR00T-H-N1.6 branch of the repository, so it cannot share an environment "
            "with N1.7. Not run against these weights."
        ),
    ),
    # -- world models ------------------------------------------------------
    ModelEntry(
        id="nvidia/Cosmos-H-Surgical-Simulator",
        task="world model",
        summary="One frame and twelve 44-D kinematic actions in, the next twelve frames out (512x288).",
        framework="cosmos-h",
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=4.3,
        code="https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator",
        run="ActionVideo2WorldInference, from the repository root",
        hardware="one GPU; about 37 GB of auxiliary Cosmos weights are fetched on first use",
        open_h=True,
        status="adapter",
        notes=(
            "The adapter needs repo_dir=<checkout>. Actions must be encoded and normalised the "
            "way the model was trained (see docs/models.md). Not run against these weights."
        ),
    ),
    ModelEntry(
        id="nvidia/Cosmos-H-Dreams",
        task="world model",
        summary="Streaming, interactive variant for dVRK tabletop suturing (44-D actions, 512x288).",
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=4.4,
        code="https://github.com/isaac-for-healthcare/Cosmos-H-Dreams",
        run="the repository's streaming demo, built on FlashDreams",
        hardware="see the repository",
        open_h=True,
        status="upstream",
        notes="A streaming server rather than a batch model; no SurgKit adapter yet.",
    ),
    ModelEntry(
        id="nvidia/Cosmos3-H-Dreams",
        task="world model",
        summary="Streaming world model for the CMR Versius robot (28-D actions at 10 Hz, 832x480).",
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=77.7,
        code="https://github.com/isaac-for-healthcare/Cosmos3-H-Dreams",
        run="the repository's streaming demo, built on FlashDreams",
        hardware="NVIDIA Hopper or Blackwell GPUs only, per the card",
        open_h=True,
        status="upstream",
        notes="No SurgKit adapter yet; could not be run on the hardware SurgKit is developed on.",
    ),
    ModelEntry(
        id="nvidia/Cosmos3-H-Embodied-Nano",
        task="world model and policy",
        summary="One 16B checkpoint with three modes: forward dynamics, inverse dynamics, policy.",
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=30.4,
        code="https://github.com/NVIDIA-Medtech/Cosmos3-H-Embodied-Nano",
        run="a plugin for NVIDIA/cosmos-framework (pinned revision); ships an HTTP policy server",
        hardware="tested by NVIDIA on H100",
        open_h=True,
        status="upstream",
        notes=(
            "The checkpoint must first be converted to the framework's DCP format. No SurgKit "
            "adapter yet; a client for its policy server is the natural route."
        ),
    ),
    # -- video ---------------------------------------------------------------
    ModelEntry(
        id="nvidia/Cosmos-H-Surgical",
        task="video generation",
        summary="Text- and image-conditioned surgical video generation (no actions).",
        license="OpenMDW-1.1",
        commercial=True,
        size_gb=61.9,
        code="https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical",
        run="torchrun --nproc-per-node=1 -m cosmos_h_surgical infer ...  (docs/inference.md)",
        hardware="see the repository; 62 GB of weights",
        status="upstream",
        notes="Trained on GraSP and synthetic video, not on Open-H. No SurgKit adapter yet.",
    ),
    ModelEntry(
        id="nvidia/Cosmos-Tokenizer-Surg",
        task="video tokenizer",
        summary="Frame autoencoder with discrete tokens for surgical video (540p, 720p, 1080p).",
        framework="cosmos-tokenizer",
        kwargs={"model": "nvidia/Cosmos-Tokenizer-Surg"},
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=0.2,
        run="ONNX encoder, quantizer and decoder per resolution",
        hardware="CPU works; about 1 GB of GPU memory per the card",
        status="verified",
        notes="Run with ONNX Runtime on frames of Open-H; see docs/models.md for the numbers.",
    ),
    # -- vision-language reasoning ------------------------------------------
    ModelEntry(
        id="nvidia/NV-Reason-CT",
        task="vision-language reasoning",
        summary="Answers questions about, and writes reports for, a chest or abdominal CT volume.",
        framework="nv-reason",
        kwargs={"model": "nvidia/NV-Reason-CT"},
        license="OpenMDW-1.1",
        commercial=True,
        size_gb=10.7,
        code="https://github.com/NVIDIA-Medtech/NV-Reason-CT",
        run="transformers AutoModelForImageTextToText with trust_remote_code=True",
        hardware="13 GB of GPU memory in bfloat16 (measured)",
        status="verified",
        notes=(
            "Loading executes Python shipped in the checkpoint. Needs transformers 5.x, which "
            "NV-Segment does not work with: give the two separate environments."
        ),
    ),
    ModelEntry(
        id="nvidia/NV-Reason-CXR-3B",
        task="vision-language reasoning",
        summary="Answers questions about a chest X-ray (Qwen2.5-VL-3B fine-tune).",
        framework="nv-reason",
        kwargs={"model": "nvidia/NV-Reason-CXR-3B"},
        license="NVIDIA Source Code License (NSCLv1), non-commercial",
        commercial=False,
        size_gb=8.2,
        code="https://github.com/NVIDIA-Medtech/NV-Reason-CXR",
        run="transformers AutoModelForImageTextToText (stock classes)",
        hardware="one GPU; the card names no minimum",
        status="adapter",
        notes="Adapter follows the card's example; not run against these weights.",
    ),
    # -- segmentation --------------------------------------------------------
    ModelEntry(
        id="nvidia/NV-Segment-CT",
        task="segmentation",
        summary="VISTA3D: 132 anatomical structures and lesions in CT, by class prompt or by clicks.",
        framework="nv-segment",
        kwargs={"model": "nvidia/NV-Segment-CT"},
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=2.6,
        code="https://github.com/NVIDIA-Medtech/NV-Segment-CTMR",
        run="HuggingFacePipelineHelper('vista3d') from the checkpoint repository",
        hardware="3 GB of GPU memory for one class (measured)",
        status="verified",
        notes=(
            "Loading executes Python shipped in the checkpoint. Works with transformers 4.50, "
            "not with 5.x."
        ),
    ),
    ModelEntry(
        id="nvidia/NV-Segment-CTMR",
        task="segmentation",
        summary="VISTA3D for CT and MRI, body and brain; prompted by class or by modality.",
        framework="nv-segment",
        kwargs={"model": "nvidia/NV-Segment-CTMR"},
        license=_NON_COMMERCIAL,
        commercial=False,
        size_gb=1.7,
        code="https://github.com/NVIDIA-Medtech/NV-Segment-CTMR",
        run="HuggingFacePipelineHelper('vista3d') from the checkpoint repository",
        hardware="as NV-Segment-CT",
        status="adapter",
        notes=(
            "Same code path as NV-Segment-CT, plus modality= in CT_BODY, MRI_BODY, MRI_BRAIN. "
            "Brain MRI must be skull-stripped and normalised first. Not run against these weights."
        ),
    ),
    # -- volume generation ---------------------------------------------------
    ModelEntry(
        id="nvidia/NV-Generate-CT",
        task="volume generation",
        summary="MAISI latent diffusion: synthetic CT volumes with paired segmentation masks.",
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=18.4,
        code="https://github.com/NVIDIA-Medtech/NV-Generate-CTMR",
        run="the repository's inference scripts and configs",
        hardware="up to 80 GB of GPU memory for 512^3 volumes, per the card",
        status="upstream",
        notes="No SurgKit adapter yet.",
    ),
    ModelEntry(
        id="nvidia/NV-Generate-MR",
        task="volume generation",
        summary="MAISI latent diffusion for MRI volumes.",
        license=_NON_COMMERCIAL,
        commercial=False,
        size_gb=2.3,
        code="https://github.com/NVIDIA-Medtech/NV-Generate-CTMR",
        run="the repository's inference scripts and configs",
        hardware="see the repository",
        status="upstream",
        notes="No SurgKit adapter yet.",
    ),
    ModelEntry(
        id="nvidia/NV-Generate-MR-Brain",
        task="volume generation",
        summary="MAISI latent diffusion for brain MRI volumes.",
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=4.3,
        code="https://github.com/NVIDIA-Medtech/NV-Generate-CTMR",
        run="the repository's inference scripts and configs",
        hardware="see the repository",
        status="upstream",
        notes="No SurgKit adapter yet.",
    ),
    # -- reconstruction ------------------------------------------------------
    ModelEntry(
        id="nvidia/NV-Raw2insights-MRI",
        task="reconstruction",
        summary="MRI reconstruction from raw k-space; small, base and large checkpoints.",
        license=_OPEN_MODEL,
        commercial=True,
        size_gb=9.7,
        code="https://github.com/NVIDIA-Medtech/NV-Raw2insights-MRI",
        run="the repository's scripts; the card gives no command",
        hardware="see the repository",
        status="upstream",
        notes="No SurgKit adapter yet.",
    ),
    ModelEntry(
        id="nvidia/NV-Raw2Insights-US",
        task="reconstruction",
        summary="Ultrasound image formation from raw channel data (two small checkpoints).",
        license="CC BY-NC 4.0",
        commercial=False,
        size_gb=0.01,
        run="none published",
        hardware="",
        status="upstream",
        notes=(
            "The weights are public but no inference code is: the card links only to related "
            "work. An adapter cannot be written from what is released."
        ),
    ),
)

_BY_KEY: Dict[str, ModelEntry] = {}
for _entry in MODELS:
    _BY_KEY[_entry.id.lower()] = _entry
    _BY_KEY[_entry.name.lower()] = _entry


def catalog(
    *, task: Optional[str] = None, status: Optional[str] = None, open_h: Optional[bool] = None
) -> List[ModelEntry]:
    """The catalogue, optionally narrowed by task (substring), status or the Open-H tag."""
    if status is not None and status not in STATUSES:
        raise ValueError("status must be one of {}, got {!r}".format(STATUSES, status))
    out = []
    for item in MODELS:
        if task and task.lower() not in item.task.lower():
            continue
        if status and item.status != status:
            continue
        if open_h is not None and item.open_h != open_h:
            continue
        out.append(item)
    return out


def find(model: str) -> Optional[ModelEntry]:
    """The entry for a Hugging Face id or bare model name (case-insensitive), or ``None``."""
    return _BY_KEY.get(str(model).strip().strip("/").lower())


def entry(model: str) -> ModelEntry:
    """As :func:`find`, but an unknown model is an error."""
    found = find(model)
    if found is None:
        raise UnknownIdError(
            "unknown model {!r}; known models: {}".format(model, ", ".join(m.id for m in MODELS))
        )
    return found


def resolve_load(name: str, kwargs: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Turn a model id given to :func:`surgkit.load` into ``(framework, kwargs)``.

    A name that is not in the catalogue is returned unchanged, to be looked up
    as a framework.
    """
    found = find(name)
    if found is None:
        return name, kwargs
    if not found.framework:
        raise SurgKitError(
            "{} is catalogued but SurgKit has no adapter for it yet.\n"
            "Upstream: {}\nRun: {}\n{}".format(
                found.id, found.code or "no code repository is published", found.run, found.notes
            )
        )
    merged = dict(found.kwargs)
    merged.update(kwargs)
    return found.framework, merged


# -- where weights live -------------------------------------------------------


def models_root() -> str:
    """Directory under which checkpoints are kept, one sub-directory per model.

    ``$SURGKIT_MODELS``, else ``models = { root = "..." }`` in the config
    file, else ``~/.cache/surgkit/models``.
    """
    root = os.environ.get("SURGKIT_MODELS")
    if not root:
        try:
            root = _config.load_config().get("models", {}).get("root")
        except Exception:
            root = None
    return os.path.abspath(os.path.expanduser(root or os.path.join("~", ".cache", "surgkit", "models")))


def local_path(model: str, *, root: Optional[str] = None) -> Optional[str]:
    """Where ``model`` is on disk: the directory itself, or its place under the root.

    Returns ``None`` if it is not there.
    """
    expanded = os.path.expanduser(str(model))
    if os.path.isdir(expanded):
        return os.path.abspath(expanded)
    found = find(model)
    name = found.name if found else str(model).strip("/").split("/")[-1]
    candidate = os.path.join(os.path.expanduser(root) if root else models_root(), name)
    return candidate if os.path.isdir(candidate) and os.listdir(candidate) else None


def download(
    model: str,
    *,
    root: Optional[str] = None,
    patterns: Optional[List[str]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> str:
    """Fetch a model's files from Hugging Face; return the local directory.

    Works for every catalogued model and for any other repository id.
    ``patterns`` limits the download to matching files (glob patterns).  The
    licence is printed first: downloading is your agreement to it, not
    SurgKit's.  Needs ``huggingface_hub`` (``pip install surgkit[data]``).
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SurgKitError("downloading models needs huggingface_hub: pip install surgkit[data]") from None
    found = find(model)
    repo_id = found.id if found else str(model)
    if "/" not in repo_id:
        raise SurgKitError("{!r} is not a catalogued model nor a Hugging Face repository id".format(model))
    target = os.path.join(os.path.expanduser(root) if root else models_root(), repo_id.split("/")[-1])
    if log:
        if found:
            use = {True: "commercial use permitted", False: "NON-COMMERCIAL use only", None: "read the card"}
            log("{}: {:.1f} GB, licence: {} ({})".format(found.id, found.size_gb, found.license, use[found.commercial]))
        log("downloading to {}".format(target))
    os.makedirs(target, exist_ok=True)
    snapshot_download(repo_id, local_dir=target, allow_patterns=patterns)
    return target


def ensure_local(model: str, *, root: Optional[str] = None, what: str = "model") -> str:
    """The local directory of ``model``, downloading it on first use."""
    path = local_path(model, root=root)
    if path is not None:
        return path
    if "/" not in str(model) and find(model) is None:
        raise SurgKitError("{} {!r} is neither a directory nor a known model id".format(what, model))
    return download(model, root=root)
