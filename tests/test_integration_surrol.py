"""SurRoL, for real.  Runs when SurgKit can reach a SurRoL installation, e.g.

    SURGKIT_SURROL_PYTHON=/path/to/surrol-env/bin/python pytest tests/test_integration_surrol.py
"""

import numpy as np
import pytest

import surgkit

pytestmark = pytest.mark.backend("surrol")

TASKS = {
    # task: (action dim, state["observation"] dim, first action field)
    "NeedleReach-v0": (5, 7, "delta_position"),
    "GauzeRetrieve-v0": (5, 19, "delta_position"),
    "NeedlePick-v0": (5, 19, "delta_position"),
    "PegTransfer-v0": (5, 19, "delta_position"),
    "NeedleRegrasp-v0": (10, 35, "psm1_delta_position"),
    "BiPegTransfer-v0": (10, 35, "psm1_delta_position"),
    "ECMReach-v0": (3, None, "camera_motion"),
    "MisOrient-v0": (1, None, "camera_motion"),
    "StaticTrack-v0": (3, None, "camera_motion"),
    "ActiveTrack-v0": (3, None, "camera_motion"),
}


@pytest.fixture(scope="module")
def needle_pick():
    env = surgkit.make("surrol/NeedlePick-v0")
    yield env
    env.close()


def test_spec_and_observation(needle_pick):
    env = needle_pick
    spec = env.spec
    assert (spec.simulator, spec.task, spec.robot) == ("surrol", "NeedlePick-v0", "dVRK PSM")
    assert spec.action.dim == 5 and spec.action.bounded
    assert spec.action.field_names == ["delta_position", "delta_rotation", "jaw"]
    assert spec.max_episode_steps == 50 and spec.has_oracle
    obs, info = env.reset(seed=0)
    surgkit.check_obs(obs, env.spec)
    assert obs["images"]["scene"].shape == (480, 640, 3)
    assert obs["images"]["scene"].std() > 5  # the renderer produced a picture, not a blank frame
    assert set(obs["state"]) == {"observation", "achieved_goal", "desired_goal"}
    assert obs["instruction"] == "pick up the needle and lift it to the target"
    frame = env.render()
    assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8


def test_seeding_makes_episodes_reproducible(needle_pick):
    env = needle_pick
    a, _ = env.reset(seed=11)
    b, _ = env.reset(seed=11)
    c, _ = env.reset(seed=12)
    assert np.allclose(a["state"]["desired_goal"], b["state"]["desired_goal"])
    assert np.allclose(a["state"]["observation"], b["state"]["observation"])
    assert not np.allclose(a["state"]["desired_goal"], c["state"]["desired_goal"])


def test_expert_succeeds_and_random_fails(needle_pick):
    expert = surgkit.evaluate(needle_pick, surgkit.load("oracle"), episodes=10).summary()
    random = surgkit.evaluate(needle_pick, surgkit.load("random"), episodes=10).summary()
    assert expert["success_rate"] >= 0.9
    assert random["success_rate"] <= 0.1
    assert expert["length"]["mean"] == 50  # SurRoL episodes run to the step limit
    assert expert["return"]["mean"] > random["return"]["mean"]


def test_step_returns_plain_python_values(needle_pick):
    env = needle_pick
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.oracle_action())
    assert type(reward) is float and type(terminated) is bool and type(truncated) is bool
    assert info == {"success": False}
    surgkit.check_obs(obs, env.spec)


def test_options_images_off_and_terminate_on_success():
    env = surgkit.make("surrol/NeedleReach-v0", images=False, terminate_on_success=True, max_episode_steps=30)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["images"] == {} and env.spec.images == {} and env.spec.max_episode_steps == 30
        report = surgkit.evaluate(env, surgkit.load("oracle"), episodes=3)
        assert all(e.terminated and e.success and e.length < 30 for e in report.episodes)
    finally:
        env.close()


@pytest.mark.parametrize("task", sorted(TASKS))
def test_every_catalogued_task_runs(task):
    action_dim, observation_dim, first_field = TASKS[task]
    env = surgkit.make("surrol/" + task)
    try:
        assert env.spec.action.dim == action_dim
        assert env.spec.action.field_names[0] == first_field
        obs, _ = env.reset(seed=1)
        surgkit.check_obs(obs, env.spec)
        if observation_dim is not None:
            assert obs["state"]["observation"].shape == (observation_dim,)
        for _ in range(3):
            action = env.oracle_action()
            assert action.shape == (action_dim,)
            obs, reward, terminated, truncated, info = env.step(action)
        surgkit.check_obs(obs, env.spec)
    finally:
        env.close()


def test_catalogue_matches_the_installation():
    assert {t.id.split("/")[1] for t in surgkit.list_tasks("surrol")} == set(TASKS)
