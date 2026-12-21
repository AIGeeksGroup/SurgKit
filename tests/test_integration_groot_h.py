"""GR00T-H, for real: the released N1.7 checkpoint on recorded Open-H episodes.

Runs when SurgKit can reach GR00T-H's environment and these are set; otherwise
it is skipped::

    export SURGKIT_GROOT_H_PYTHON=/envs/groot-h/bin/python
    export SURGKIT_TEST_GROOT_H_MODEL=/data/models/GR00T-H-N1.7     # or the Hugging Face id
    export SURGKIT_TEST_OPEN_H_DIR=/data/open-h                     # with episodes of the sub-dataset below

    surgkit open-h download Surgical/hamlyn/tissue_retraction --dest /data/open-h --episodes 2

The thresholds are loose on purpose: the test checks that the adapter drives
the model correctly, not how good the model is.  Episodes 0 and 1 of this
sub-dataset are in its training split.
"""

import os

import numpy as np
import pytest

import surgkit
from surgkit import open_h
from surgkit.eval import evaluate_open_loop, hold_policy

HAMLYN = "Surgical/hamlyn/tissue_retraction"
TAG = "hamlyn_dvrk_30hz"
CAMERAS = {"endoscope": "color", "wrist_left": "wrist_left", "wrist_right": "wrist_right"}
STATE = {
    "left_arm_pose": ["state.left_arm_cartesian", 0, 7],
    "left_arm_gripper": ["state.left_arm_cartesian", 7, 8],
    "right_arm_pose": ["state.right_arm_cartesian", 0, 7],
    "right_arm_gripper": ["state.right_arm_cartesian", 7, 8],
}
#: The 16 numbers of the action: per arm, position (m), quaternion, jaw angle.
METRICS = {
    "left position": ["position", 0, 3],
    "left rotation": ["quaternion", 3, 7],
    "left gripper": ["scalar", 7, 8],
    "right position": ["position", 8, 11],
    "right rotation": ["quaternion", 11, 15],
    "right gripper": ["scalar", 15, 16],
}


@pytest.mark.backend("groot-h")
def test_groot_h_predicts_recorded_hamlyn_actions():
    model = os.environ.get("SURGKIT_TEST_GROOT_H_MODEL")
    root = os.environ.get("SURGKIT_TEST_OPEN_H_DIR")
    if not model or not root:
        pytest.skip("set SURGKIT_TEST_GROOT_H_MODEL and SURGKIT_TEST_OPEN_H_DIR to run this test")
    pytest.importorskip("pyarrow")
    try:
        dataset = open_h.load(HAMLYN, root, episodes=[0])
    except surgkit.SurgKitError as exc:
        pytest.skip(str(exc))
    episode = dataset[0]
    options = {"stride": 40, "horizon": 50, "metrics": METRICS}

    with surgkit.load("groot-h", model_path=model, embodiment_tag=TAG, cameras=CAMERAS, state=STATE) as policy:
        assert policy.action_horizon == 50 and policy.action_offsets == list(range(50))
        assert policy.action_keys == list(STATE)
        policy.bind_spec(dataset.spec)
        policy.reset()
        chunk = policy.act(episode.obs(0))
        assert chunk.shape == (50, 16) and chunk.dtype == np.float32 and np.isfinite(chunk).all()
        for start in (3, 11):  # the model returns unit quaternions
            assert np.allclose(np.linalg.norm(chunk[:, start : start + 4], axis=1), 1.0, atol=1e-3)
        policy.reset()
        assert np.array_equal(policy.act(episode.obs(0)), chunk)  # the sampling is seeded
        model_report = evaluate_open_loop(policy, dataset, **options)

    zero = evaluate_open_loop(surgkit.load("zero"), dataset, **options).episodes[0]
    hold = evaluate_open_loop(hold_policy("state"), dataset, **options).episodes[0]
    result = model_report.episodes[0]
    assert result.error is None and result.steps == hold.steps == zero.steps > 0
    # Far better than predicting nothing, and within centimetres and tens of degrees of the recording.
    assert result.mae < 0.5 * zero.mae
    assert result.metrics["right position"] < 0.03 and result.metrics["left position"] < 0.03
    assert result.metrics["right rotation"] < 45 and result.metrics["left rotation"] < 45
    assert len(result.metrics_horizon["right position"]) == 50
    print()
    for name, row in (("groot-h", result), ("hold", hold), ("zero", zero)):
        print(name, "mae {:.5f}".format(row.mae), {k: round(v, 5) for k, v in row.metrics.items()})
