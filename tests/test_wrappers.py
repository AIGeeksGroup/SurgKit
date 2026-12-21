import numpy as np
import pytest

import surgkit
from surgkit import wrappers
from surgkit.frameworks.base import Perception, WorldModel
from surgkit.types import ActionSpec


def first_obs(env, seed=0):
    return env.reset(seed=seed)[0]


def test_image_noise_is_reproducible_per_seed_and_leaves_the_source_untouched():
    base = surgkit.make("toy/Reach-v0")
    clean = first_obs(base, 3)["images"]["scene"].copy()
    env = wrappers.ImageNoise(surgkit.make("toy/Reach-v0"), sigma=25.0)
    a = first_obs(env, 3)["images"]["scene"]
    b = first_obs(env, 3)["images"]["scene"]
    c = first_obs(env, 4)["images"]["scene"]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, clean)
    assert a.shape == c.shape and not np.array_equal(a, c)
    error = a.astype(float) - clean.astype(float)
    assert 15 < error.std() < 30  # clipping at 0/255 removes part of the noise
    surgkit.check_obs(first_obs(env, 3), env.spec)


def test_two_policies_see_the_same_perturbation():
    env = wrappers.ActionNoise(surgkit.make("toy/Reach-v0"), sigma=0.3)
    a = surgkit.evaluate(env, surgkit.load("oracle"), episodes=4)
    b = surgkit.evaluate(env, surgkit.load("oracle"), episodes=4)
    assert [e.length for e in a.episodes] == [e.length for e in b.episodes]


def test_brightness_and_occlusion():
    env = wrappers.ImageBrightness(surgkit.make("toy/Reach-v0"), gain=0.5)
    dim = first_obs(env)["images"]["scene"]
    clean = first_obs(surgkit.make("toy/Reach-v0"))["images"]["scene"]
    assert dim.mean() == pytest.approx(clean.mean() / 2, rel=0.02)

    env = wrappers.ImageOcclusion(surgkit.make("toy/Reach-v0"), fraction=0.25, colour=(255, 0, 255))
    obs = first_obs(env, 1)
    covered = np.all(obs["images"]["scene"] == (255, 0, 255), axis=2)
    assert covered.mean() == pytest.approx(0.25, abs=0.02)
    again, *_ = env.step(env.spec.action.zeros())
    assert np.array_equal(np.all(again["images"]["scene"] == (255, 0, 255), axis=2), covered)  # stays put
    moving = wrappers.ImageOcclusion(surgkit.make("toy/Reach-v0"), fraction=0.25, colour=(255, 0, 255), per_step=True)
    first = np.all(first_obs(moving, 1)["images"]["scene"] == (255, 0, 255), axis=2)
    second = np.all(moving.step(moving.spec.action.zeros())[0]["images"]["scene"] == (255, 0, 255), axis=2)
    assert not np.array_equal(first, second)
    with pytest.raises(ValueError):
        wrappers.ImageOcclusion(surgkit.make("toy/Reach-v0"), fraction=1.5)


def test_camera_selection_limits_a_wrapper():
    env = wrappers.ImageNoise(surgkit.make("toy/Reach-v0"), sigma=50, cameras=["other"])
    clean = first_obs(surgkit.make("toy/Reach-v0"), 2)["images"]["scene"]
    assert np.array_equal(first_obs(env, 2)["images"]["scene"], clean)


def test_state_noise_and_instruction_override():
    env = wrappers.StateNoise(surgkit.make("toy/Reach-v0"), sigma=0.1, keys=["tip_position"])
    clean = first_obs(surgkit.make("toy/Reach-v0"), 5)["state"]
    noisy = first_obs(env, 5)["state"]
    assert not np.allclose(noisy["tip_position"], clean["tip_position"])
    assert np.array_equal(noisy["goal_position"], clean["goal_position"])
    assert noisy["tip_position"].dtype == np.float32

    env = wrappers.InstructionOverride(surgkit.make("toy/Reach-v0"), "touch the green dot")
    assert first_obs(env)["instruction"] == "touch the green dot"
    assert env.step(env.spec.action.zeros())[0]["instruction"] == "touch the green dot"


def test_action_delay_shifts_actions():
    env = wrappers.ActionDelay(surgkit.make("toy/Reach-v0"), steps=2)
    start = first_obs(env, 0)["state"]["tip_position"].copy()
    push = np.array([1, 0, 0, 0], np.float32)
    after1 = env.step(push)[0]["state"]["tip_position"]
    after2 = env.step(push)[0]["state"]["tip_position"]
    after3 = env.step(push)[0]["state"]["tip_position"]
    assert np.allclose(after1, start) and np.allclose(after2, start)  # zeros were applied
    assert after3[0] > start[0]
    with pytest.raises(ValueError):
        wrappers.ActionDelay(surgkit.make("toy/Reach-v0"), steps=-1)


def test_perturbations_degrade_the_expert_monotonically():
    rates = []
    for sigma in (0.0, 1.0, 3.0):
        env = wrappers.ActionNoise(surgkit.make("toy/Reach-v0"), sigma=sigma)
        rates.append(surgkit.evaluate(env, surgkit.load("oracle"), episodes=30).summary()["success_rate"])
    assert rates[0] == 1.0 and rates[0] >= rates[1] >= rates[2] and rates[2] < 1.0


def test_time_limit():
    env = wrappers.TimeLimit(surgkit.make("toy/Reach-v0"), 3)
    env.reset(seed=0)
    flags = [env.step(env.spec.action.zeros())[3] for _ in range(3)]
    assert flags == [False, False, True]


def test_apply_wrappers_from_descriptions():
    env = wrappers.apply_wrappers(
        surgkit.make("toy/Reach-v0"),
        [{"type": "image_noise", "sigma": 5.0}, {"type": "action_delay", "steps": 1}],
    )
    assert isinstance(env, wrappers.ActionDelay) and isinstance(env.env, wrappers.ImageNoise)
    assert env.unwrapped.spec.id == "toy/Reach-v0" and env.spec.id == "toy/Reach-v0"
    with pytest.raises(ValueError, match="unknown wrapper"):
        wrappers.apply_wrappers(surgkit.make("toy/Reach-v0"), [{"type": "nope"}])
    with pytest.raises(ValueError, match="needs a 'type'"):
        wrappers.apply_wrappers(surgkit.make("toy/Reach-v0"), [{"sigma": 1}])
    assert "image_noise" in wrappers.wrapper_names()


def test_perception_overlay_adds_masks_and_scores():
    class Red(Perception):
        def predict(self, image, **kwargs):
            return {
                "mask": (image[..., 0] > 150).astype(np.uint8),
                "probability": image[..., 0].astype(np.float32) / 255.0,
                "score": np.array([0.5, 0.25]),
            }

    env = wrappers.PerceptionOverlay(surgkit.make("toy/Reach-v0"), Red(), camera="scene")
    obs = first_obs(env)
    assert obs["images"]["scene.mask"].shape == (96, 96, 3)
    assert set(np.unique(obs["images"]["scene.mask"])) <= {0, 255}
    assert np.allclose(obs["state"]["scene.score"], [0.5, 0.25])
    # A probability map is data, not a mask: it must not be thresholded at zero.
    assert "scene.probability" not in obs["images"]
    assert obs["state"]["scene.probability"].shape == (96 * 96,)
    surgkit.check_obs(obs)


# -- world model as an environment --------------------------------------------


class Counter(WorldModel):
    """Generates frames whose brightness counts the actions applied so far."""

    frames_per_action = 1.0
    actions_per_call = 4

    def __init__(self):
        self.calls = []

    def generate(self, frames, actions, *, prompt=None, seed=None):
        self.calls.append((len(actions), seed, prompt))
        start = int(frames[-1].max())
        return np.stack([np.full((8, 8, 3), start + i + 1, np.uint8) for i in range(len(actions))])


def test_world_model_env_generates_in_blocks():
    model = Counter()
    env = surgkit.WorldModelEnv(
        model,
        np.zeros((8, 8, 3), np.uint8),
        ActionSpec.box(2),
        max_episode_steps=8,
        instruction="suture",
        judge=lambda frames: len(frames) > 8,
    )
    obs, info = env.reset(seed=10)
    surgkit.check_obs(obs, env.spec)
    stale, brightness, success = [], [], []
    for _ in range(8):
        obs, reward, terminated, truncated, info = env.step(np.zeros(2))
        stale.append(info["stale"])
        brightness.append(int(obs["images"]["camera"].max()))
        success.append(info.get("success"))
    assert stale == [True, True, True, False] * 2
    assert brightness == [0, 0, 0, 4, 4, 4, 4, 8]  # refreshes when a block completes
    assert success == [None, None, None, False, False, False, False, True]
    assert truncated and not terminated
    assert model.calls == [(4, 10, "suture"), (4, 11, "suture")]
    assert len(env.frames) == 9


def test_world_model_env_runs_under_the_evaluator_with_a_per_episode_frame():
    model = Counter()
    env = surgkit.WorldModelEnv(
        model, lambda seed: np.full((8, 8), seed or 0, np.uint8), ActionSpec.box(2), max_episode_steps=8
    )
    report = surgkit.evaluate(env, surgkit.load("zero"), seeds=[3, 5], n_action_steps=4)
    assert [e.length for e in report.episodes] == [8, 8]
    assert report.summary()["success_rate"] is None  # no judge: unknown, not failed
    with pytest.raises(RuntimeError):
        surgkit.WorldModelEnv(model, np.zeros((8, 8, 3), np.uint8), ActionSpec.box(2)).step(np.zeros(2))
