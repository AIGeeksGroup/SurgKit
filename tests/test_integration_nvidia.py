"""NVIDIA's medical models, for real: released weights, real scans, real frames.

Each test runs when SurgKit can reach the model's environment and the data it
needs is named in the environment; otherwise it is skipped::

    export SURGKIT_MODELS=/data/models                  # where the weights are (or will be downloaded)
    export SURGKIT_NV_SEGMENT_PYTHON=/envs/nv-segment/bin/python
    export SURGKIT_NV_REASON_PYTHON=/envs/nv-reason/bin/python
    export SURGKIT_COSMOS_TOKENIZER_PYTHON=/envs/onnx/bin/python
    export SURGKIT_MONAI_PYTHON=/envs/monai/bin/python
    export SURGKIT_TEST_CT=/data/Task09_Spleen/imagesTr/spleen_10.nii.gz        # an abdominal CT
    export SURGKIT_TEST_CT_SPLEEN=/data/Task09_Spleen/labelsTr/spleen_10.nii.gz # its spleen mask
    export SURGKIT_TEST_FRAME=/data/frame.png                                   # a surgical video frame

The thresholds are loose on purpose: these tests check that the adapters
drive the models correctly, not how good the models are.
"""

import os

import numpy as np
import pytest

import surgkit


def _need(variable):
    value = os.environ.get(variable)
    if not value or not os.path.exists(value):
        pytest.skip("set {} to run this test".format(variable))
    return value


def _dice(a, b):
    return 2.0 * np.logical_and(a, b).sum() / (a.sum() + b.sum())


def _reference(path):
    nibabel = pytest.importorskip("nibabel")
    return nibabel.load(path).get_fdata() > 0


@pytest.mark.backend("nv-segment")
def test_nv_segment_ct_finds_the_spleen_by_name_and_by_click():
    ct, label = _need("SURGKIT_TEST_CT"), _need("SURGKIT_TEST_CT_SPLEEN")
    truth = _reference(label)
    with surgkit.load("nvidia/NV-Segment-CT") as model:
        by_name = model.predict(ct, labels=["spleen", "liver"])["mask"]
        assert by_name.shape == truth.shape and by_name.dtype == np.uint8
        assert set(np.unique(by_name)) == {0, 1, 3}
        assert _dice(by_name == 3, truth) > 0.9
        click = np.argwhere(truth).mean(axis=0).round().astype(int).tolist()
        by_click = model.predict(ct, points=[click])["mask"]
        assert set(np.unique(by_click)) == {0, 1}
        assert _dice(by_click == 1, truth) > 0.8


@pytest.mark.backend("nv-reason")
def test_nv_reason_ct_answers_and_shows_its_reasoning():
    ct = _need("SURGKIT_TEST_CT")
    with surgkit.load("nvidia/NV-Reason-CT") as model:
        answer = model.ask(ct, "Is the spleen enlarged? Answer briefly.", region="abdomen", max_new_tokens=128)
        assert answer.text and "</think>" not in answer.text
        assert answer.reasoning and answer.raw.count("</think>") == 1
        assert answer.extras["new_tokens"] > 0 and answer.extras["truncated"] is False
        again = model.ask(ct, "Is the spleen enlarged? Answer briefly.", region="abdomen", max_new_tokens=128)
        assert again.text == answer.text  # greedy decoding
        direct = model.ask(ct, "Is the spleen enlarged? Answer briefly.", region="abdomen",
                           thinking=False, max_new_tokens=128)
        assert direct.reasoning == ""


@pytest.mark.backend("cosmos-tokenizer")
def test_surgical_tokenizer_reconstructs_a_real_frame():
    pillow = pytest.importorskip("PIL.Image")
    frame = np.asarray(pillow.open(_need("SURGKIT_TEST_FRAME")).convert("RGB"))
    with surgkit.load("nvidia/Cosmos-Tokenizer-Surg") as model:
        out = model.predict(frame)
        assert out["reconstruction"].shape == frame.shape and out["reconstruction"].dtype == np.uint8
        assert out["tokens"].dtype == np.int32 and out["tokens"].shape[2] == 2
        assert 0 <= out["tokens"].min() and out["tokens"].max() < 64000  # 8*8*8*5*5*5 codes
        assert out["psnr"][0] > 25.0
        decoded = model.predict(out["tokens"], size=list(frame.shape[:2]))["reconstruction"]
        assert np.array_equal(decoded, out["reconstruction"])


@pytest.mark.backend("monai")
def test_a_monai_volume_bundle_runs_on_a_file_and_answers_on_its_grid():
    ct, label = _need("SURGKIT_TEST_CT"), _need("SURGKIT_TEST_CT_SPLEEN")
    truth = _reference(label)
    kwargs = {"bundle": "spleen_ct_segmentation", "device": "cpu"}
    if os.environ.get("SURGKIT_TEST_BUNDLE_DIR"):
        kwargs["bundle_dir"] = os.environ["SURGKIT_TEST_BUNDLE_DIR"]
    with surgkit.load("monai", **kwargs) as model:
        out = model.predict(ct)
        assert out["mask"].shape == truth.shape and out["mask"].dtype == np.uint8
        assert out["probability"].shape == truth.shape and out["probability"].dtype == np.float32
        assert _dice(out["mask"] == 1, truth) > 0.9
