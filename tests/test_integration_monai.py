"""MONAI, for real.  Runs when SurgKit can reach a MONAI installation, e.g.

    SURGKIT_MONAI_PYTHON=/path/to/monai-env/bin/python pytest tests/test_integration_monai.py

The first run downloads the ``endoscopic_tool_segmentation`` bundle (about
40 MB) into ``$SURGKIT_TEST_BUNDLE_DIR`` or SurgKit's cache.
"""

import os

import numpy as np
import pytest

import surgkit

pytestmark = pytest.mark.backend("monai")


@pytest.fixture(scope="module")
def segmenter():
    kwargs = {"bundle": "endoscopic_tool_segmentation", "device": "cpu"}
    if os.environ.get("SURGKIT_TEST_BUNDLE_DIR"):
        kwargs["bundle_dir"] = os.environ["SURGKIT_TEST_BUNDLE_DIR"]
    model = surgkit.load("monai", **kwargs)
    yield model
    model.close()


def test_segments_a_frame_at_its_own_size(segmenter):
    frame = (np.random.default_rng(0).random((300, 500, 3)) * 255).astype(np.uint8)
    out = segmenter.predict(frame)
    assert set(out) == {"mask", "probability"}
    assert out["mask"].shape == (300, 500) and out["mask"].dtype == np.uint8
    assert set(np.unique(out["mask"])) <= {0, 1}
    assert out["probability"].shape == (300, 500) and out["probability"].dtype == np.float32
    assert 0.0 <= out["probability"].min() and out["probability"].max() <= 1.0
    assert np.array_equal(out["mask"], (out["probability"] > 0.5).astype(np.uint8))


def test_prediction_is_deterministic(segmenter):
    frame = (np.random.default_rng(1).random((240, 320, 3)) * 255).astype(np.uint8)
    assert np.array_equal(segmenter.predict(frame)["probability"], segmenter.predict(frame)["probability"])


def test_rejects_inputs_it_cannot_interpret(segmenter):
    with pytest.raises((ValueError, surgkit.RemoteError), match="expected an RGB frame"):
        segmenter.predict(np.zeros((8, 8), np.float32))


def test_overlay_on_a_simulator_camera(segmenter):
    env = surgkit.wrappers.PerceptionOverlay(surgkit.make("toy/Reach-v0"), segmenter, camera="scene")
    obs, _ = env.reset(seed=0)
    assert obs["images"]["scene.mask"].shape == (96, 96, 3)
    assert obs["state"]["scene.probability"].shape == (96 * 96,)
    surgkit.check_obs(obs)
