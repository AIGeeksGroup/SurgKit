"""Adapter for NVIDIA's NV-Reason models: questions in words about medical images.

* ``nvidia/NV-Reason-CT`` -- a chest or abdominal CT *volume*; writes
  structured reports and answers questions, optionally showing its reasoning;
* ``nvidia/NV-Reason-CXR-3B`` -- a chest X-ray *image* (a Qwen2.5-VL-3B
  fine-tune).

Both are loaded with transformers' ``AutoModelForImageTextToText``; they
differ in what they take as the image and in how the prompt is built, which is
what ``kind`` selects.

Things to know:

* NV-Reason-CT needs ``trust_remote_code=True``: **loading it executes the
  Python files inside the checkpoint** (``model.py``, ``processor.py``).  The
  adapter does this by default for the CT kind, because the model cannot be
  loaded otherwise; pass ``trust_remote_code=False`` to refuse.
* NV-Reason-CT pins ``transformers==5.6.2`` and ``monai>=1.5.1``.  NV-Segment
  does not load under transformers 5, so the two need separate environments.
* Measured with NV-Reason-CT in bfloat16 on an L4: 13 GB of GPU memory, a
  320-token abdominal report in 28 s.
* The answers are a model's output, not a radiologist's reading.

>>> ct = surgkit.load("nvidia/NV-Reason-CT")
>>> ct.ask("scan.nii.gz", "Write a structured abdominal CT report.", region="abdomen").text
"""

from __future__ import annotations

import re
import shutil
import tempfile
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..errors import SurgKitError
from ..models import local_path
from . import _volumes
from .base import Answer, ImageInput, Reasoner

KINDS = ("ct", "cxr")
REGIONS = ("chest", "abdomen")


def split_reasoning(raw: str) -> Dict[str, str]:
    """Separate a model's visible reasoning and tagged answer from its reply.

    Handles the two conventions the NV-Reason models use: reasoning that ends
    with ``</think>`` (with or without an opening tag), and a final
    ``<answer> ... </answer>`` summary.
    """
    reasoning = ""
    text = raw
    if "</think>" in raw:
        reasoning, _, text = raw.partition("</think>")
        reasoning = reasoning.replace("<think>", "").strip()
    tagged = re.search(r"<answer>(.*?)</answer>", text, flags=re.S)
    return {
        "text": text.strip(),
        "reasoning": reasoning,
        "tagged": tagged.group(1).strip() if tagged else "",
    }


class NVReason(Reasoner):
    """An NV-Reason checkpoint as a SurgKit reasoner.

    Parameters
    ----------
    model:
        Hugging Face id or the path of a checkpoint directory.  A model that
        is already in SurgKit's models directory is used from there; otherwise
        transformers downloads it to its own cache.
    kind:
        ``"ct"`` or ``"cxr"``; by default read off the model name.
    dtype:
        Torch dtype name; default ``bfloat16`` for CT and ``float16`` for CXR,
        as the model cards use.
    max_new_tokens:
        Default length limit of an answer.
    """

    def __init__(
        self,
        model: str = "nvidia/NV-Reason-CT",
        *,
        kind: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        max_new_tokens: int = 2048,
        trust_remote_code: Optional[bool] = None,
        models_dir: Optional[str] = None,
    ) -> None:
        if kind is None:
            kind = "cxr" if "cxr" in str(model).lower() else "ct"
        if kind not in KINDS:
            raise ValueError("kind must be one of {}, got {!r}".format(KINDS, kind))
        self.kind = kind
        self.max_new_tokens = int(max_new_tokens)
        if trust_remote_code is None:
            trust_remote_code = kind == "ct"
        if kind == "ct" and not trust_remote_code:
            raise SurgKitError(
                "NV-Reason-CT can only be loaded with trust_remote_code=True, which executes "
                "the Python files inside the checkpoint"
            )
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise SurgKitError(
                "NV-Reason needs PyTorch and transformers ({}); see docs/models.md".format(exc)
            ) from None
        self._torch = torch
        self._device = _volumes.pick_device(torch, device)
        source = local_path(model, root=models_dir) or model
        self.model_source = source
        torch_dtype = getattr(torch, dtype or ("bfloat16" if kind == "ct" else "float16"))
        options: Dict[str, Any] = {"trust_remote_code": True} if trust_remote_code else {}
        if kind == "ct":
            loaded = AutoModelForImageTextToText.from_pretrained(
                source, dtype=torch_dtype, attn_implementation="sdpa", **options
            )
        else:
            loaded = AutoModelForImageTextToText.from_pretrained(source, torch_dtype=torch_dtype, **options)
        self._model = loaded.eval().to(self._device)
        self._processor = AutoProcessor.from_pretrained(source, **options)
        self._scratch = tempfile.mkdtemp(prefix="surgkit-nvreason-")

    # -- Reasoner ----------------------------------------------------------

    def ask(
        self,
        image: ImageInput,
        question: str,
        *,
        region: Optional[str] = None,
        thinking: bool = True,
        max_new_tokens: Optional[int] = None,
        spacing: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> Answer:
        """Ask one question about one image.

        For the CT kind, ``image`` is the path of a NIfTI volume in Hounsfield
        units (or an array ``(X, Y, Z)`` with ``spacing`` in millimetres);
        ``region`` is ``"chest"`` or ``"abdomen"`` and selects the part of the
        scan the model looks at (``None``: a centred crop, which the model
        card warns may miss the anatomy); ``thinking`` lets the model reason
        before it answers.

        For the CXR kind, ``image`` is the path of an image file or an array
        ``uint8 (H, W)`` or ``(H, W, 3)``; ``region`` and ``thinking`` do not
        apply.

        Decoding is greedy, so the same question gives the same answer.
        """
        if kwargs:
            raise TypeError("unexpected arguments: {}".format(", ".join(sorted(kwargs))))
        limit = int(max_new_tokens or self.max_new_tokens)
        if self.kind == "ct":
            inputs, cleanup = self._ct_inputs(image, str(question), region, thinking, spacing)
        else:
            if region is not None:
                raise ValueError("region applies to CT volumes only")
            inputs, cleanup = self._cxr_inputs(image, str(question)), None
        try:
            inputs = inputs.to(self._device)
            with self._torch.inference_mode():
                generated = self._model.generate(
                    **inputs, max_new_tokens=limit, do_sample=False, use_cache=True
                )
        finally:
            if cleanup:
                cleanup()
        new_tokens = generated[:, inputs.input_ids.shape[1] :]
        raw = self._processor.batch_decode(
            new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        parts = split_reasoning(raw)
        extras: Dict[str, Any] = {"new_tokens": int(new_tokens.shape[1]), "truncated": int(new_tokens.shape[1]) >= limit}
        if parts["tagged"]:
            extras["tagged_answer"] = parts["tagged"]
        return Answer(text=parts["text"], reasoning=parts["reasoning"], raw=raw, extras=extras)

    def close(self) -> None:
        self._model = None
        self._processor = None
        scratch, self._scratch = getattr(self, "_scratch", None), None
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)
        torch = getattr(self, "_torch", None)
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- internals ---------------------------------------------------------

    def _ct_inputs(self, image, question, region, thinking, spacing):
        import os

        if region is not None and region not in REGIONS:
            raise ValueError("region must be None or one of {}, got {!r}".format(REGIONS, region))
        path, temporary = _volumes.volume_file(image, spacing, self._scratch, what="CT volume")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=bool(thinking)
        )
        try:
            inputs = self._processor(
                text=prompt, images3d=[path], anatomy_region=region, return_tensors="pt"
            )
        except BaseException:
            if temporary:
                os.remove(path)
            raise
        return inputs, (lambda: os.remove(path)) if temporary else None

    def _cxr_inputs(self, image, question):
        try:
            from PIL import Image
        except ImportError:
            raise SurgKitError("the CXR model needs Pillow (pip install pillow)") from None
        if _volumes.is_path(image):
            picture = Image.open(image).convert("RGB")
        else:
            array = np.asarray(image)
            if array.dtype != np.uint8 or array.ndim not in (2, 3):
                raise ValueError(
                    "expected an image file or an array uint8 (H, W) or (H, W, 3), got {} {}".format(
                        array.shape, array.dtype
                    )
                )
            picture = Image.fromarray(array).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": picture}, {"type": "text", "text": question}],
            }
        ]
        text = self._processor.apply_chat_template(messages, add_generation_prompt=True)
        return self._processor(text=text, images=[picture], return_tensors="pt")
