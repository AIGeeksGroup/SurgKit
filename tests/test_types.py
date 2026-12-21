import json

import numpy as np
import pytest

from surgkit.types import (
    ActionField,
    ActionSpec,
    ArraySpec,
    EnvSpec,
    check_obs,
    make_obs,
    spec_from_obs,
    to_uint8_image,
)


def test_make_obs_normalises_types():
    obs = make_obs(
        images={"cam": np.zeros((4, 5), dtype=np.float64)},
        state={"q": [1, 2, 3], "scalar": 2.0},
        instruction="do it",
    )
    assert obs["images"]["cam"].shape == (4, 5, 3)
    assert obs["images"]["cam"].dtype == np.uint8
    assert obs["state"]["q"].dtype == np.float32 and obs["state"]["q"].shape == (3,)
    assert obs["state"]["scalar"].shape == (1,)
    check_obs(obs)


def test_to_uint8_image_conversions():
    assert to_uint8_image(np.full((2, 2, 3), 0.5)).max() == 128  # float in [0, 1] is scaled
    assert to_uint8_image(np.full((2, 2, 3), 2.0)).max() == 255  # and clipped
    assert to_uint8_image(np.zeros((2, 2, 4), np.uint8)).shape == (2, 2, 3)  # alpha dropped
    assert to_uint8_image(np.full((2, 2, 1), 300, np.int32)).max() == 255
    with pytest.raises(ValueError):
        to_uint8_image(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        to_uint8_image(np.zeros(5))


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"images": {}, "state": {}},
        {"images": {"c": np.zeros((2, 2, 3))}, "state": {}, "instruction": ""},
        {"images": {}, "state": {"q": np.zeros(3)}, "instruction": ""},
        {"images": {}, "state": {}, "instruction": 3},
    ],
)
def test_check_obs_rejects(bad):
    with pytest.raises(ValueError):
        check_obs(bad)


def test_check_obs_against_spec():
    obs = make_obs(images={"cam": np.zeros((4, 4, 3), np.uint8)}, state={"q": np.zeros(3)})
    images, state = spec_from_obs(obs)
    spec = EnvSpec("s/t", "s", "t", ActionSpec.box(2), images=images, state=state)
    check_obs(obs, spec)
    wrong_shape = make_obs(images={"cam": np.zeros((4, 4, 3), np.uint8)}, state={"q": np.zeros(4)})
    with pytest.raises(ValueError, match="shape"):
        check_obs(wrong_shape, spec)
    wrong_keys = make_obs(images={}, state={"q": np.zeros(3)})
    with pytest.raises(ValueError, match="do not match"):
        check_obs(wrong_keys, spec)


def test_action_spec_basics():
    spec = ActionSpec.box(
        4, -1, 1, [ActionField("pos", 0, 3), ActionField("jaw", 3, 4)], control="delta"
    )
    assert spec.bounded
    assert spec.field("jaw") == slice(3, 4)
    assert spec.field_names == ["pos", "jaw"]
    assert np.array_equal(spec.clip([2, -2, 0.5, 0]), np.array([1, -1, 0.5, 0], np.float32))
    with pytest.raises(ValueError):
        spec.validate([0, 0, 0])
    with pytest.raises(ValueError):
        spec.validate([0, 0, np.nan, 0])
    with pytest.raises(KeyError):
        spec.field("nope")
    sample = spec.sample(np.random.default_rng(0))
    assert sample.shape == (4,) and np.all(np.abs(sample) <= 1)


def test_action_spec_rejects_inconsistent_definitions():
    with pytest.raises(ValueError):
        ActionSpec(dim=2, low=(0.0,), high=(1.0, 1.0))
    with pytest.raises(ValueError):
        ActionSpec.box(2, fields=[ActionField("x", 1, 3)])


def test_unbounded_action_spec_samples_and_round_trips():
    spec = ActionSpec.box(3, -np.inf, np.inf)
    assert not spec.bounded
    assert np.all(np.isfinite(spec.sample(np.random.default_rng(0))))
    # Infinite bounds must survive JSON, which is how specs cross processes.
    again = ActionSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert again == spec


def test_env_spec_json_round_trip():
    spec = EnvSpec(
        id="sim/Task-v0",
        simulator="sim",
        task="Task-v0",
        action=ActionSpec.box(2, [-1, -2], [1, 2], [ActionField("a", 0, 2, "both")], "c", "d"),
        images={"cam": ArraySpec((8, 8, 3), "uint8", "front")},
        state={"q": ArraySpec((7,))},
        robot="PSM",
        instruction="reach",
        max_episode_steps=50,
        control_hz=30.0,
        has_oracle=True,
        extras={"k": [1, 2]},
    )
    assert EnvSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec
