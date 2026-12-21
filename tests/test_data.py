import json
import os

import numpy as np
import pytest

import surgkit
from surgkit import data
from surgkit.cli import main
from surgkit.eval import rollout
from surgkit.frameworks.baselines import FunctionPolicy
from surgkit.types import ActionSpec, EnvSpec


def play_oracle(env, seed, max_steps=1000):
    """The scripted expert's trajectory for one seed, produced without surgkit.data."""
    obs, _ = env.reset(seed=seed)
    observations, actions, rewards = [obs], [], []
    success = False
    while len(actions) < max_steps:
        action = env.oracle_action()
        obs, reward, terminated, truncated, info = env.step(action)
        observations.append(obs)
        actions.append(action)
        rewards.append(reward)
        success = info["success"]
        if terminated or truncated:
            break
    return observations, np.stack(actions), rewards, success


def handmade(actions, **kwargs):
    """A dataset built in memory: one episode per array of actions, nothing else stored."""
    spec = EnvSpec(
        id="hand/made", simulator="hand", task="made", action=ActionSpec.box(actions[0].shape[1])
    )

    def make(i, array):
        return lambda: data.Episode(lambda: {"action": array}, index=i)

    return data.Dataset(spec, [make(i, a) for i, a in enumerate(actions)], **kwargs)


# -- episodes and datasets ----------------------------------------------------


def test_episode_loads_lazily_and_release_drops_the_arrays():
    loads = []

    def loader():
        loads.append(1)
        return {
            "action": np.zeros((3, 2), dtype=np.float32),
            "state.joints": np.arange(8, dtype=np.float64).reshape(4, 2),
            "image.cam": np.full((4, 2, 2, 3), 7, dtype=np.uint8),
        }

    episode = data.Episode(loader, index=7, instruction="cut the thread", meta={"seed": 1})
    assert loads == []  # nothing is read before it is needed
    assert len(episode) == 3 and episode.observations == 4
    episode.obs(0)
    episode.frames("cam")
    assert len(loads) == 1  # one read serves every access
    episode.release()
    assert len(loads) == 1
    assert episode.actions.shape == (3, 2) and len(loads) == 2  # read again on next use
    assert (episode.index, episode.instruction, episode.meta) == (7, "cut the thread", {"seed": 1})


def test_episode_observations_are_canonical():
    arrays = {
        "action": np.zeros((2, 3), dtype=np.float32),
        "reward": np.zeros(2, dtype=np.float32),  # neither state nor image: not observed
        "state.pose": np.arange(12, dtype=np.float64).reshape(3, 2, 2),
        "image.grey": np.full((3, 4, 5), 9, dtype=np.uint8),
    }
    episode = data.Episode(lambda: arrays, index=2, instruction="hold")
    obs = episode.obs(2)
    surgkit.check_obs(obs)
    assert obs["instruction"] == "hold" and set(obs["state"]) == {"pose"}
    assert obs["state"]["pose"].dtype == np.float32
    assert obs["state"]["pose"].tolist() == [8.0, 9.0, 10.0, 11.0]  # flattened
    assert obs["images"]["grey"].shape == (4, 5, 3) and (obs["images"]["grey"] == 9).all()
    for t in (3, -1):
        with pytest.raises(IndexError, match="episode 2 has no observation {}".format(t)):
            episode.obs(t)


def test_episode_without_stored_observations_counts_one_per_action():
    episode = data.Episode(lambda: {"action": np.zeros((5, 2), dtype=np.float32)})
    assert episode.observations == 5
    assert episode.obs(4) == {"images": {}, "state": {}, "instruction": ""}


def test_dataset_is_a_sequence_of_fresh_episodes():
    dataset = handmade([np.zeros((2, 3)), np.ones((4, 3))], name="mine", info={"source": "test"})
    assert len(dataset) == 2 and [len(e) for e in dataset] == [2, 4]
    assert [e.index for e in dataset] == [0, 1] and dataset[-1].index == 1
    assert dataset[0] is not dataset[0]  # the dataset holds on to no episode
    assert repr(dataset) == "<Dataset mine episodes=2 action_dim=3>"
    assert dataset.info == {"source": "test"}
    assert handmade([np.zeros((1, 3))]).name == "hand/made"  # the spec's id by default
    with pytest.raises(IndexError):
        dataset[2]


def test_mean_action_weighs_every_step_equally():
    short = np.zeros((1, 2), dtype=np.float32)
    long = np.array([[4.0, -8.0]] * 3, dtype=np.float32)
    dataset = handmade([short, long])
    mean = dataset.mean_action()
    assert mean.dtype == np.float32 and mean.tolist() == [3.0, -6.0]  # not [2, -4]
    assert dataset.mean_action(1).tolist() == [0.0, 0.0]  # the first episode only
    assert dataset.mean_action(5).tolist() == [3.0, -6.0]
    for empty, count in ((data.Dataset(dataset.spec, []), None), (dataset, 0)):
        with pytest.raises(surgkit.SurgKitError, match="no actions to average"):
            empty.mean_action(count)


# -- collecting and reloading -------------------------------------------------


def test_trajectory_recorder_keeps_every_observation_and_action(toy_env):
    recorder = data.TrajectoryRecorder()
    policy = surgkit.load("oracle")
    policy.bind(toy_env)
    result = rollout(toy_env, policy, seed=4, recorder=recorder)
    arrays = recorder.arrays()
    steps = result.length
    assert steps > 2
    assert arrays["action"].shape == (steps, 4) and arrays["action"].dtype == np.float32
    assert arrays["reward"].shape == (steps,)
    assert float(arrays["reward"].sum()) == result.episode_return
    assert arrays["state.tip_position"].shape == (steps + 1, 3)  # includes the reset observation
    assert arrays["state.tip_position"].dtype == np.float32
    assert arrays["image.scene"].shape == (steps + 1, 96, 96, 3)
    assert arrays["image.scene"].dtype == np.uint8
    assert recorder.instruction == toy_env.spec.instruction
    rollout(toy_env, policy, seed=4, max_steps=2, recorder=recorder)
    assert recorder.arrays()["action"].shape == (2, 4)  # each rollout starts from a clean recorder


def test_trajectory_recorder_can_drop_images_or_cameras():
    obs = {
        "images": {"left": np.zeros((4, 4, 3), np.uint8), "right": np.ones((4, 4, 3), np.uint8)},
        "state": {"joints": [1.0, 2.0]},
        "instruction": "tie a knot",
    }
    recorder = data.TrajectoryRecorder(cameras=["right"])
    recorder.add(None, obs, None, None)
    recorder.add(None, obs, np.ones(2), 0.5)
    arrays = recorder.arrays()
    assert set(arrays) == {"action", "reward", "state.joints", "image.right"}
    assert arrays["image.right"].shape == (2, 4, 4, 3) and (arrays["image.right"] == 1).all()
    assert arrays["reward"].tolist() == [0.5] and recorder.instruction == "tie a knot"
    recorder = data.TrajectoryRecorder(images=False)
    recorder.add(None, obs, None, None)
    assert set(recorder.arrays()) == {"action", "reward", "state.joints"}
    assert recorder.arrays()["action"].shape == (0, 0)  # no action yet
    recorder.clear()
    assert set(recorder.arrays()) == {"action", "reward"} and recorder.instruction == ""


def test_collect_round_trip_reproduces_the_rollouts(tmp_path):
    env = surgkit.make("toy/PickLift-v0")
    out = str(tmp_path / "demos")
    dataset = data.collect(env, surgkit.load("oracle"), out, episodes=3, base_seed=5)
    assert len(dataset) == 3 and dataset.name == "demos"
    assert dataset.spec == env.spec
    assert dataset.info == {"policy": "oracle", "path": out}
    for i, episode in enumerate(dataset):
        observations, actions, rewards, success = play_oracle(env, 5 + i)
        assert success and episode.index == i
        assert episode.actions.dtype == np.float32 and np.array_equal(episode.actions, actions)
        assert len(episode) == len(actions) and episode.observations == len(actions) + 1
        assert episode.instruction == "grasp the object and lift it to the target"
        assert episode.meta == {
            "seed": 5 + i, "length": len(actions), "success": True, "return": sum(rewards)
        }
        for t, expected in enumerate(observations):
            obs = episode.obs(t)
            surgkit.check_obs(obs, dataset.spec)
            assert obs["instruction"] == expected["instruction"]
            assert np.array_equal(obs["images"]["scene"], expected["images"]["scene"])
            assert set(obs["state"]) == set(expected["state"])
            for name, value in expected["state"].items():
                assert np.array_equal(obs["state"][name], value)
    env.close()


def test_collected_dataset_is_one_index_and_one_archive_per_episode(toy_env, tmp_path):
    out = str(tmp_path / "demos")
    dataset = data.collect(toy_env, surgkit.load("oracle"), out, episodes=2)
    assert sorted(os.listdir(out)) == ["dataset.json", "episode_000000.npz", "episode_000001.npz"]
    with open(os.path.join(out, "dataset.json")) as handle:
        index = json.load(handle)
    assert index["format"] == data.FORMAT == "surgkit-trajectories-1"
    assert index["policy"] == "oracle" and index["only_successful"] is False
    assert [e["file"] for e in index["episodes"]] == ["episode_000000.npz", "episode_000001.npz"]
    assert index["spec"] == toy_env.spec.to_dict()
    again = data.load(out)
    assert again.spec == dataset.spec and len(again) == 2
    for a, b in zip(again, dataset):
        assert np.array_equal(a.actions, b.actions) and a.meta == b.meta
        assert a.instruction == b.instruction == toy_env.spec.instruction


def test_collect_names_the_policy(toy_env, tmp_path):
    still = FunctionPolicy(lambda obs: np.zeros(4))
    unnamed = data.collect(toy_env, still, str(tmp_path / "a"), episodes=1, max_steps=2)
    assert unnamed.info["policy"] == "FunctionPolicy"
    named = data.collect(
        toy_env, still, str(tmp_path / "b"), episodes=1, max_steps=2, policy_name="still"
    )
    assert named.info["policy"] == "still"


def test_collect_without_images_stores_states_and_actions_only(toy_env, tmp_path):
    out = str(tmp_path / "demos")
    dataset = data.collect(toy_env, surgkit.load("oracle"), out, episodes=2, images=False)
    assert dataset.spec.images == {} and dataset.spec.state == toy_env.spec.state
    episode = dataset[0]
    obs = episode.obs(0)
    surgkit.check_obs(obs, dataset.spec)
    assert obs["images"] == {} and set(obs["state"]) == set(toy_env.spec.state)
    with np.load(os.path.join(out, "episode_000000.npz")) as archive:
        assert not [key for key in archive.files if key.startswith("image.")]
    with pytest.raises(KeyError, match="episode 0 has no camera 'scene'"):
        episode.frames("scene")


def test_collect_keeps_only_the_named_cameras(toy_env, tmp_path):
    policy = surgkit.load("oracle")
    kept = data.collect(toy_env, policy, str(tmp_path / "a"), episodes=1, cameras=["scene"])
    assert kept.spec.images == toy_env.spec.images and "scene" in kept[0].obs(0)["images"]
    dropped = data.collect(toy_env, policy, str(tmp_path / "b"), episodes=1, cameras=["wrist"])
    assert dropped.spec.images == {} and dropped[0].obs(0)["images"] == {}


def test_frames_returns_every_stored_frame_of_a_camera(toy_env, tmp_path):
    dataset = data.collect(toy_env, surgkit.load("oracle"), str(tmp_path / "d"), episodes=1)
    episode = dataset[0]
    frames = episode.frames("scene")
    assert frames.dtype == np.uint8 and frames.shape == (len(episode) + 1, 96, 96, 3)
    for t in (0, len(episode)):
        assert np.array_equal(frames[t], episode.obs(t)["images"]["scene"])
    assert not np.array_equal(frames[0], frames[-1])  # the tool tip moved
    with pytest.raises(KeyError, match="episode 0 has no camera 'wrist'"):
        episode.frames("wrist")


def test_collect_uses_consecutive_seeds_from_base_seed(toy_env, tmp_path):
    dataset = data.collect(
        toy_env, surgkit.load("random"), str(tmp_path / "d"), episodes=3, base_seed=40, max_steps=3
    )
    assert [e.meta["seed"] for e in dataset] == [40, 41, 42]
    goals = [e.obs(0)["state"]["goal_position"] for e in dataset]
    for seed, goal in zip((40, 41, 42), goals):
        obs, _ = toy_env.reset(seed=seed)
        assert np.array_equal(goal, obs["state"]["goal_position"])


def test_max_steps_cuts_every_episode_short(toy_env, tmp_path):
    dataset = data.collect(
        toy_env, surgkit.load("zero"), str(tmp_path / "d"), episodes=2, max_steps=5
    )
    for episode in dataset:
        assert len(episode) == 5 and episode.observations == 6
        assert episode.meta["length"] == 5 and episode.meta["success"] is False
        assert episode.meta["return"] == -5.0
        assert not episode.actions.any()


def test_only_successful_discards_failures_and_tries_further_seeds(toy_env, tmp_path):
    # Six steps are enough for the expert from some starting positions only.
    outcomes = [play_oracle(toy_env, seed, max_steps=6)[3] for seed in range(15)]
    expected = [seed for seed, success in enumerate(outcomes) if success][:3]
    assert len(expected) == 3 and expected != [0, 1, 2]
    lines = []
    out = str(tmp_path / "demos")
    dataset = data.collect(
        toy_env, surgkit.load("oracle"), out, episodes=3, only_successful=True, max_steps=6,
        log=lines.append,
    )
    assert [e.meta["seed"] for e in dataset] == expected
    assert all(e.meta["success"] for e in dataset)
    discarded = [line for line in lines if "not successful, discarded" in line]
    assert len(discarded) == expected[-1] + 1 - 3 and len(lines) == expected[-1] + 1
    assert sorted(os.listdir(out)) == ["dataset.json"] + [
        "episode_00000{}.npz".format(i) for i in range(3)
    ]  # numbered by position, without gaps
    with open(os.path.join(out, "dataset.json")) as handle:
        assert json.load(handle)["only_successful"] is True


def test_only_successful_gives_up_after_five_times_the_episodes(toy_env, tmp_path):
    out = str(tmp_path / "demos")
    with pytest.raises(surgkit.SurgKitError, match="only 0 of 2 episodes succeeded in 10 attempts"):
        data.collect(
            toy_env, surgkit.load("zero"), out, episodes=2, only_successful=True, max_steps=3
        )
    assert not os.path.exists(os.path.join(out, "dataset.json"))
    with pytest.raises(surgkit.SurgKitError, match="is not a SurgKit dataset"):
        data.load(out)


def test_collect_refuses_to_replace_a_dataset_unless_told_to(toy_env, tmp_path):
    out = str(tmp_path / "demos")
    first = data.collect(toy_env, surgkit.load("oracle"), out, episodes=2)
    kept = [np.array(e.actions) for e in first]
    with pytest.raises(surgkit.SurgKitError, match="already holds a dataset; pass overwrite=True"):
        data.collect(toy_env, surgkit.load("zero"), out, episodes=1, max_steps=3)
    untouched = data.load(out)
    assert untouched.info["policy"] == "oracle" and len(untouched) == 2
    assert all(np.array_equal(e.actions, a) for e, a in zip(untouched, kept))
    replaced = data.collect(
        toy_env, surgkit.load("zero"), out, episodes=1, max_steps=3, overwrite=True
    )
    assert replaced.info["policy"] == "zero" and len(replaced) == 1
    assert len(data.load(out)) == 1 and len(data.load(out)[0]) == 3


def test_failed_overwrite_does_not_leave_a_mixed_dataset(toy_env, tmp_path):
    out = str(tmp_path / "demos")
    first = data.collect(toy_env, surgkit.load("oracle"), out, episodes=2)
    kept = [np.array(e.actions) for e in first]
    state = {"episode": 0}

    def reset():
        state["episode"] += 1

    def act(obs):
        if state["episode"] == 2:
            raise RuntimeError("model crashed")
        return np.zeros(4)

    with pytest.raises(RuntimeError, match="model crashed"):
        data.collect(
            toy_env, FunctionPolicy(act, reset), out, episodes=2, max_steps=2, overwrite=True
        )
    try:
        survivor = data.load(out)
    except surgkit.SurgKitError:
        return  # no dataset at all would be an honest outcome
    assert [len(e) for e in survivor] == [e.meta["length"] for e in survivor]
    assert all(np.array_equal(e.actions, a) for e, a in zip(survivor, kept))


def test_loading_a_directory_that_is_not_a_dataset(tmp_path):
    with pytest.raises(surgkit.SurgKitError, match=r"not a SurgKit dataset \(no dataset.json\)$"):
        data.load(str(tmp_path))
    with pytest.raises(surgkit.SurgKitError, match="is not a SurgKit dataset"):
        data.load(str(tmp_path / "missing"))
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text("{}")
    with pytest.raises(surgkit.SurgKitError, match="looks like a LeRobot dataset.*load_lerobot"):
        data.load(str(tmp_path))
    (tmp_path / "dataset.json").write_text('{"format": "surgkit-trajectories-0"}')
    with pytest.raises(surgkit.SurgKitError, match="has format 'surgkit-trajectories-0', expected"):
        data.load(str(tmp_path))


# -- LeRobot v2 ---------------------------------------------------------------

DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
TASKS = ["grasp the needle", "pull the thread tight"]
HWC = ["height", "width", "channel"]


def feature(dtype, shape, names=None):
    return {"dtype": dtype, "shape": list(shape), "names": names}


#: States and one action vector, no cameras.
PLAIN = {
    "action": feature("float32", [3], ["dx", "dy", "grip"]),
    "observation.state": feature("float32", [4]),
    "timestamp": feature("float32", [1]),
    "task_index": feature("int64", [1]),
}

#: As a surgical recording usually looks: two video cameras, numeric and text observations.
VIDEO = dict(
    PLAIN,
    **{
        "observation.meta.clutch": feature("int64", [1]),
        "observation.meta.tool": feature("string", [1]),
        "observation.images.endoscope": feature("video", [32, 48, 3], HWC),
        "observation.images.wrist": feature("video", [16, 32, 3], HWC),
    }
)


def numbers(features, key, index, length):
    """What the synthetic datasets store for a numeric feature: distinct, exact in float32."""
    width = features[key]["shape"][0]
    grid = np.arange(length * width, dtype=np.float32).reshape(length, width)
    return grid / 8.0 + 10.0 * index + 100.0 * sorted(features).index(key)


def brightness(index, length):
    """The grey level of each synthetic video frame: it says which frame of which episode."""
    return 40 + 20 * np.arange(length) + 5 * index


def columns(features, index, length):
    """One episode of every feature, keyed by feature name."""
    out = {}
    for key, spec in features.items():
        if spec["dtype"] == "video":
            height, width = spec["shape"][:2]
            levels = brightness(index, length)[:, None, None, None]
            out[key] = np.broadcast_to(levels, (length, height, width, 3)).astype(np.uint8)
        elif spec["dtype"] == "string":
            out[key] = ["{} of episode {}".format(key, index)] * length
        elif spec["dtype"].startswith("int"):
            out[key] = numbers(features, key, index, length).astype(np.int64)
        else:
            out[key] = numbers(features, key, index, length)
    return out


def write_jsonl(path, rows):
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def write_lerobot(root, features, episodes, records=None, tasks=None, **info):
    """Write a LeRobot v2.1 dataset and return its directory.

    ``episodes`` holds one ``{feature: values}`` dict per episode; values of video
    features are frames and go to an mp4 file, everything else to the episode's
    parquet file.  ``records`` and ``tasks`` are the rows of ``meta/episodes.jsonl``
    and ``meta/tasks.jsonl``; a file is not written for ``None``.  Further keywords
    replace entries of ``meta/info.json`` (``None`` removes one).
    """
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root = str(root)
    meta = {
        "codebase_version": "v2.1",
        "robot_type": "dvrk",
        "fps": 10,
        "total_episodes": len(episodes),
        "chunks_size": 1000,
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": features,
    }
    for key, value in info.items():
        if value is None:
            meta.pop(key, None)
        else:
            meta[key] = value
    os.makedirs(os.path.join(root, "meta"))
    with open(os.path.join(root, "meta", "info.json"), "w") as handle:
        json.dump(meta, handle)
    if records is not None:
        write_jsonl(os.path.join(root, "meta", "episodes.jsonl"), records)
    if tasks is not None:
        write_jsonl(os.path.join(root, "meta", "tasks.jsonl"), tasks)
    for index, episode in enumerate(episodes):
        place = {"episode_chunk": index // meta["chunks_size"], "episode_index": index}
        table = {}
        for key, values in episode.items():
            if features.get(key, {}).get("dtype") == "video":
                write_video(os.path.join(root, VIDEO_PATH.format(video_key=key, **place)), values)
            elif isinstance(values, np.ndarray):
                kind = pa.int64() if values.dtype.kind == "i" else pa.float32()
                table[key] = pa.array(values.tolist(), type=pa.list_(kind, values.shape[1]))
            else:
                table[key] = pa.array(values)
        path = os.path.join(root, meta["data_path"].format(**place))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pq.write_table(pa.table(table), path)
    return root


def write_video(path, frames):
    iio = pytest.importorskip("imageio.v3")
    pytest.importorskip("imageio_ffmpeg")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    iio.imwrite(path, frames, plugin="FFMPEG", fps=10)


def make_lerobot(root, features=PLAIN, lengths=(5, 3), **info):
    """The usual synthetic dataset: every feature filled in, one task per episode."""
    episodes = [columns(features, i, n) for i, n in enumerate(lengths)]
    records = [
        {"episode_index": i, "tasks": [TASKS[i % len(TASKS)]], "length": n}
        for i, n in enumerate(lengths)
    ]
    tasks = [{"task_index": i, "task": task} for i, task in enumerate(TASKS)]
    return write_lerobot(root, features, episodes, records=records, tasks=tasks, **info)


@pytest.fixture(scope="module")
def video_root(tmp_path_factory):
    """Two episodes (8 and 6 steps) with two cameras stored as video.  Read-only."""
    return make_lerobot(tmp_path_factory.mktemp("lerobot") / "suturing", VIDEO, lengths=(8, 6))


def test_lerobot_plain_action_feature_is_passed_through_untouched(tmp_path):
    root = make_lerobot(tmp_path / "suturing")
    dataset = data.load_lerobot(root)
    assert len(dataset) == 2 and dataset.name == "suturing"
    spec = dataset.spec
    assert (spec.id, spec.simulator, spec.task) == ("lerobot/suturing", "lerobot", "suturing")
    assert spec.robot == "dvrk" and spec.control_hz == 10.0
    assert spec.extras == {"lerobot_version": "v2.1"}
    assert spec.action.dim == 3 and spec.action.fields == () and not spec.action.bounded
    assert spec.action.control == "dataset actions (action): dx, dy, grip"
    assert dataset.info == {"path": root, "fps": 10, "features": sorted(PLAIN)}
    for i, length in enumerate((5, 3)):
        episode = dataset[i]
        assert episode.index == i and episode.meta == {"episode_index": i, "length": length}
        assert episode.actions.dtype == np.float32 and episode.actions.shape == (length, 3)
        assert np.array_equal(episode.actions, numbers(PLAIN, "action", i, length))
    assert np.allclose(
        dataset.mean_action(),
        np.concatenate([numbers(PLAIN, "action", i, n) for i, n in enumerate((5, 3))]).mean(axis=0),
    )


def test_lerobot_name_can_be_given(tmp_path):
    dataset = data.load_lerobot(make_lerobot(tmp_path / "suturing"), name="lab/knots")
    assert dataset.name == "lab/knots"
    assert dataset.spec.id == "lerobot/lab/knots" and dataset.spec.task == "lab/knots"


def test_lerobot_default_cameras_and_state(video_root):
    dataset = data.load_lerobot(video_root)
    spec = dataset.spec
    # Every observation.images.* feature is a camera; every other numeric observation is
    # state, text is not, and features outside observation.* are neither.
    assert {cam: s.shape for cam, s in spec.images.items()} == {
        "endoscope": (32, 48, 3), "wrist": (16, 32, 3)
    }
    assert {name: s.shape for name, s in spec.state.items()} == {
        "state": (4,), "meta.clutch": (1,)
    }
    assert spec.images["wrist"].description == "observation.images.wrist"
    assert spec.state["state"].description == "observation.state"
    episode = dataset[1]
    obs = episode.obs(2)
    surgkit.check_obs(obs, spec)
    assert np.array_equal(obs["state"]["state"], numbers(VIDEO, "observation.state", 1, 6)[2])
    clutch = numbers(VIDEO, "observation.meta.clutch", 1, 6)[2].astype(np.int64)  # as stored
    assert np.array_equal(obs["state"]["meta.clutch"], clutch)
    assert obs["state"]["meta.clutch"].dtype == np.float32


def test_lerobot_video_has_one_frame_per_step_in_order(video_root):
    dataset = data.load_lerobot(video_root)
    for i, length in enumerate((8, 6)):
        episode = dataset[i]
        assert len(episode) == length and episode.observations == length
        for camera, shape in (("endoscope", (32, 48, 3)), ("wrist", (16, 32, 3))):
            frames = episode.frames(camera)
            assert frames.dtype == np.uint8 and frames.shape == (length,) + shape
            levels = frames.reshape(length, -1).mean(axis=1)
            assert np.abs(levels - brightness(i, length)).max() < 4  # h264 is lossy
        image = episode.obs(length - 1)["images"]["endoscope"]
        assert abs(image.mean() - brightness(i, length)[-1]) < 4
        with pytest.raises(IndexError):
            episode.obs(length)


def test_lerobot_surplus_video_frames_are_matched_by_frame_index(tmp_path):
    # Some published episodes hold more frames than steps; frame_index says which belong.
    camera = "observation.images.endoscope"
    features = dict(
        PLAIN, **{camera: feature("video", [32, 48, 3], HWC), "frame_index": feature("int64", [1])}
    )
    episode = columns(features, 0, 4)
    episode[camera] = columns(features, 0, 6)[camera]          # six frames for four steps
    episode["frame_index"] = np.array([[0], [2], [3], [5]], dtype=np.int64)
    root = write_lerobot(tmp_path / "ds", features, [episode])
    loaded = data.load_lerobot(root)[0]
    with pytest.warns(UserWarning, match="4 steps but 6 frames of .*selected by frame_index"):
        frames = loaded.frames("endoscope")
    assert len(frames) == loaded.observations == len(loaded) == 4
    levels = frames.reshape(4, -1).mean(axis=1)
    assert np.abs(levels - brightness(0, 6)[[0, 2, 3, 5]]).max() < 4


def test_lerobot_surplus_video_frames_without_an_index_are_cut_at_the_end(tmp_path):
    camera = "observation.images.endoscope"
    features = dict(PLAIN, **{camera: feature("video", [32, 48, 3], HWC)})
    episode = columns(features, 0, 4)
    episode[camera] = columns(features, 0, 5)[camera]
    root = write_lerobot(tmp_path / "ds", features, [episode])
    loaded = data.load_lerobot(root)[0]
    with pytest.warns(UserWarning, match="4 steps but 5 frames of .*kept the first 4"):
        frames = loaded.frames("endoscope")
    levels = frames.reshape(4, -1).mean(axis=1)
    assert np.abs(levels - brightness(0, 5)[:4]).max() < 4


def test_lerobot_actions_are_read_without_decoding_the_videos(video_root, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "_read_video", lambda path: pytest.fail("decoded " + path))
    dataset = data.load_lerobot(video_root)
    episode = dataset[0]
    assert np.array_equal(episode.actions, numbers(VIDEO, "action", 0, 8)) and len(episode) == 8
    assert dataset.mean_action().shape == (3,)
    monkeypatch.undo()
    assert episode.frames("wrist").shape[0] == 8          # the rest is still there on demand
    assert np.array_equal(episode.actions, numbers(VIDEO, "action", 0, 8))


def test_lerobot_single_task_is_the_instruction_when_episodes_are_not_listed(tmp_path):
    root = write_lerobot(
        tmp_path / "ds", PLAIN, [columns(PLAIN, i, 3) for i in range(2)],
        tasks=[{"task_index": 0, "task": TASKS[0]}],
    )
    assert [e.instruction for e in data.load_lerobot(root)] == [TASKS[0]] * 2


def test_lerobot_cameras_and_state_can_be_selected_and_renamed(video_root):
    dataset = data.load_lerobot(
        video_root,
        cameras={"main": "observation.images.wrist"},
        state={"pose": "observation.state"},
    )
    assert {cam: s.shape for cam, s in dataset.spec.images.items()} == {"main": (16, 32, 3)}
    assert list(dataset.spec.state) == ["pose"]
    obs = dataset[0].obs(0)
    surgkit.check_obs(obs, dataset.spec)
    assert np.array_equal(obs["state"]["pose"], numbers(VIDEO, "observation.state", 0, 8)[0])
    no_cameras = data.load_lerobot(video_root, cameras={}, state={})
    assert no_cameras[0].obs(0) == {"images": {}, "state": {}, "instruction": TASKS[0]}
    assert no_cameras[0].observations == 8  # one per action when nothing else is stored
    with pytest.raises(surgkit.SurgKitError, match="no camera feature 'observation.images.left'"):
        data.load_lerobot(video_root, cameras={"left": "observation.images.left"})
    with pytest.raises(surgkit.SurgKitError, match="no state feature 'observation.joints'"):
        data.load_lerobot(video_root, state={"joints": "observation.joints"})


def test_lerobot_multi_key_actions_are_concatenated_into_named_fields(tmp_path):
    features = {
        "action.psm1.joint_position": feature("float32", [3]),
        "action.psm1.gripper": feature("float32", [1]),
        "action.psm2.joint_position": feature("float32", [2]),
        "observation.state": feature("float32", [4]),
    }
    root = make_lerobot(tmp_path / "bimanual", features, lengths=(4,))
    keys = ["action.psm2.joint_position", "action.psm1.gripper", "action.psm1.joint_position"]
    dataset = data.load_lerobot(root, action=keys)
    action = dataset.spec.action
    assert action.dim == 6 and action.field_names == keys  # in the order asked for
    assert [(f.start, f.stop) for f in action.fields] == [(0, 2), (2, 3), (3, 6)]
    assert action.control == "dataset actions ({})".format(", ".join(keys))
    recorded = dataset[0].actions
    assert recorded.shape == (4, 6) and recorded.dtype == np.float32
    for key in keys:
        assert np.array_equal(recorded[:, action.field(key)], numbers(features, key, 0, 4))
    single = data.load_lerobot(root, action=["action.psm1.gripper"])
    assert single.spec.action.dim == 1 and single.spec.action.fields == ()
    assert data.load_lerobot(root, action="action.psm2.joint_position").spec.action.dim == 2
    with pytest.raises(surgkit.SurgKitError) as excinfo:
        data.load_lerobot(root)
    message = str(excinfo.value)
    assert "has no feature 'action'" in message and "Pass action=[...]" in message
    assert all(key in message for key in keys)


def test_lerobot_instruction_comes_from_the_tasks_file(tmp_path):
    # Episode records name their task in words (LeRobot's own form) ...
    listed = data.load_lerobot(make_lerobot(tmp_path / "listed"))
    assert [e.instruction for e in listed] == TASKS
    assert listed[1].obs(0)["instruction"] == TASKS[1]
    # ... or by its index in meta/tasks.jsonl.
    episodes = [columns(PLAIN, i, 3) for i in range(3)]
    records = [{"episode_index": i, "task_index": t, "length": 3} for i, t in enumerate((1, 0, 1))]
    tasks = [{"task_index": i, "task": task} for i, task in enumerate(TASKS)]
    root = write_lerobot(tmp_path / "indexed", PLAIN, episodes, records=records, tasks=tasks)
    indexed = data.load_lerobot(root)
    assert [e.instruction for e in indexed] == [TASKS[1], TASKS[0], TASKS[1]]


@pytest.mark.parametrize("key", ["instruction.text", "language_instruction"])
def test_lerobot_instruction_comes_from_a_string_feature_without_tasks(tmp_path, key):
    features = dict(PLAIN, **{key: feature("string", [1])})
    episodes = [columns(features, i, 3) for i in range(2)]
    episodes[0][key] = ["scan the left kidney"] * 3
    episodes[1][key] = [["scan the spine"]] * 3  # some datasets store a list of one string
    records = [{"episode_index": i, "length": 3} for i in range(2)]
    root = write_lerobot(tmp_path / "scans", features, episodes, records=records)
    dataset = data.load_lerobot(root)
    assert [e.instruction for e in dataset] == ["scan the left kidney", "scan the spine"]
    assert dataset[0].obs(1)["instruction"] == "scan the left kidney"
    assert key not in dataset.spec.state


def test_lerobot_instruction_feature_can_be_named_and_tasks_take_precedence(tmp_path):
    features = dict(
        PLAIN,
        **{"observation.meta.tool": feature("string", [1]), "note": feature("string", [1])}
    )
    episodes = [columns(features, 0, 3)]
    root = write_lerobot(tmp_path / "noted", features, episodes)
    assert data.load_lerobot(root)[0].instruction == ""  # no tasks, no conventional feature
    assert data.load_lerobot(root, instruction="note")[0].instruction == "note of episode 0"
    with pytest.raises(surgkit.SurgKitError, match="has no feature 'remark'"):
        data.load_lerobot(root, instruction="remark")
    records = [{"episode_index": 0, "tasks": [TASKS[0]], "length": 3}]
    root = write_lerobot(tmp_path / "both", features, episodes, records=records)
    assert data.load_lerobot(root, instruction="note")[0].instruction == TASKS[0]


def test_lerobot_without_episode_list_falls_back_to_the_declared_count(tmp_path):
    features = dict(PLAIN, **{"instruction.text": feature("string", [1])})
    episodes = [columns(features, i, n) for i, n in enumerate((4, 2, 3))]
    root = write_lerobot(tmp_path / "bare", features, episodes)
    assert not os.path.exists(os.path.join(root, "meta", "episodes.jsonl"))
    dataset = data.load_lerobot(root)
    assert len(dataset) == 3 and [len(e) for e in dataset] == [4, 2, 3]
    assert [e.meta for e in dataset] == [{"episode_index": i, "length": None} for i in range(3)]
    assert dataset[2].instruction == "instruction.text of episode 2"
    assert np.array_equal(dataset[1].actions, numbers(features, "action", 1, 2))
    assert len(data.load_lerobot(root, episodes=[2])) == 1


def test_lerobot_state_missing_from_the_data_is_skipped_with_a_warning(tmp_path):
    features = dict(PLAIN, **{"observation.Wrench": feature("float32", [6])})
    episode = columns(features, 0, 4)
    del episode["observation.Wrench"]  # declared in info.json, absent from the file
    root = write_lerobot(tmp_path / "ds", features, [episode])
    with pytest.warns(UserWarning, match="missing from the data, left out: observation.Wrench"):
        dataset = data.load_lerobot(root)
    assert set(dataset.spec.state) == {"state"}  # the spec describes what is stored
    obs = dataset[0].obs(0)
    assert set(obs["state"]) == {"state"}
    surgkit.check_obs(obs, dataset.spec)
    assert np.array_equal(obs["state"]["state"], numbers(features, "observation.state", 0, 4)[0])


def test_lerobot_state_named_by_the_user_must_be_in_the_data(tmp_path):
    features = dict(PLAIN, **{"observation.Wrench": feature("float32", [6])})
    episode = columns(features, 0, 4)
    del episode["observation.Wrench"]
    root = write_lerobot(tmp_path / "ds", features, [episode])
    dataset = data.load_lerobot(root, state={"wrench": "observation.Wrench"})
    with pytest.raises(surgkit.SurgKitError, match="episode 0 of .* has no column 'observation.W"):
        dataset[0].obs(0)


def test_lerobot_action_missing_from_the_data_is_an_error(tmp_path):
    episode = columns(PLAIN, 0, 4)
    del episode["action"]
    root = write_lerobot(tmp_path / "ds", PLAIN, [episode])
    dataset = data.load_lerobot(root)  # the metadata alone looks fine
    assert dataset.spec.action.dim == 3
    with pytest.raises(surgkit.SurgKitError, match="episode 0 of .* has no column 'action'"):
        dataset[0].actions


def test_lerobot_episodes_can_be_selected(tmp_path):
    root = make_lerobot(tmp_path / "ds", lengths=(5, 3, 4))
    dataset = data.load_lerobot(root, episodes=[2, 0])
    assert len(dataset) == 2
    assert [e.meta["episode_index"] for e in dataset] == [0, 2]  # in the dataset's order
    assert [e.index for e in dataset] == [0, 1]  # position in this selection
    assert np.array_equal(dataset[1].actions, numbers(PLAIN, "action", 2, 4))
    assert dataset[1].instruction == TASKS[0]
    with pytest.raises(surgkit.SurgKitError, match=r"has no episode\(s\) \[3, 7\]"):
        data.load_lerobot(root, episodes=[7, 1, 3])


def test_lerobot_episodes_are_found_in_their_chunk(tmp_path):
    root = make_lerobot(tmp_path / "ds", lengths=(2, 2, 3, 2, 4), chunks_size=2)
    assert sorted(os.listdir(os.path.join(root, "data"))) == [
        "chunk-000", "chunk-001", "chunk-002"
    ]
    assert os.listdir(os.path.join(root, "data", "chunk-002")) == ["episode_000004.parquet"]
    dataset = data.load_lerobot(root)
    assert [len(e) for e in dataset] == [2, 2, 3, 2, 4]
    assert np.array_equal(dataset[4].actions, numbers(PLAIN, "action", 4, 4))


def test_lerobot_episode_missing_from_a_partial_download(tmp_path):
    root = make_lerobot(tmp_path / "ds")
    os.remove(os.path.join(root, DATA_PATH.format(episode_chunk=0, episode_index=1)))
    dataset = data.load_lerobot(root)
    assert len(dataset[0]) == 5
    with pytest.raises(surgkit.SurgKitError, match="cannot read .*episode_000001.parquet.*in part"):
        dataset[1].actions


def test_lerobot_missing_video_is_an_error(tmp_path):
    features = dict(PLAIN, **{"observation.images.endoscope": feature("video", [32, 48, 3], HWC)})
    episode = columns(features, 0, 3)
    del episode["observation.images.endoscope"]
    root = write_lerobot(tmp_path / "ds", features, [episode])
    pytest.importorskip("imageio.v3")
    with pytest.raises(surgkit.SurgKitError, match="cannot decode .*episode_000000.mp4"):
        data.load_lerobot(root)[0].frames("endoscope")
    undeclared = write_lerobot(tmp_path / "undeclared", features, [episode], video_path=None)
    with pytest.raises(surgkit.SurgKitError, match="as video but has no video_path"):
        data.load_lerobot(undeclared)[0].obs(0)
    assert len(data.load_lerobot(undeclared)[0].actions) == 3  # actions do not need the video


def test_lerobot_image_features_are_decoded_from_the_table(tmp_path):
    image = pytest.importorskip("PIL.Image")
    import io

    rng = np.random.default_rng(0)
    pictures = rng.integers(0, 256, (3, 6, 8, 3), dtype=np.uint8)
    encoded = []
    for picture in pictures:
        buffer = io.BytesIO()
        image.fromarray(picture).save(buffer, format="PNG")
        encoded.append({"bytes": buffer.getvalue(), "path": "frame.png"})
    features = dict(
        PLAIN, **{"observation.image": feature("image", [3, 6, 8], ["channel", "height", "width"])}
    )
    episode = columns(features, 0, 3)
    episode["observation.image"] = encoded
    dataset = data.load_lerobot(write_lerobot(tmp_path / "ds", features, [episode]))
    assert dataset.spec.images["image"].shape == (6, 8, 3)  # declared channel-first
    assert np.array_equal(dataset[0].frames("image"), pictures)  # PNG is lossless
    surgkit.check_obs(dataset[0].obs(2), dataset.spec)


def test_lerobot_rejects_what_it_cannot_read(tmp_path):
    with pytest.raises(surgkit.SurgKitError, match=r"is not a LeRobot dataset \(no meta/info.json"):
        data.load_lerobot(str(tmp_path))
    newer = make_lerobot(tmp_path / "newer", codebase_version="v3.0")
    with pytest.raises(surgkit.SurgKitError, match="is LeRobot v3.0; only the v2 layout"):
        data.load_lerobot(newer)
    older = make_lerobot(tmp_path / "older", codebase_version="v1.6")
    with pytest.raises(surgkit.SurgKitError, match="is LeRobot v1.6; only the v2 layout"):
        data.load_lerobot(older)
    undeclared = make_lerobot(tmp_path / "undeclared", codebase_version=None)
    with pytest.raises(surgkit.SurgKitError, match="is LeRobot of an unknown version"):
        data.load_lerobot(undeclared)
    assert len(data.load_lerobot(make_lerobot(tmp_path / "v20", codebase_version="v2.0"))) == 2


def test_cli_openloop_reads_a_lerobot_dataset(tmp_path, capsys):
    features = {
        "action": feature("float32", [3]),
        "action.joint_positions": feature("float32", [5]),
        "observation.state": feature("float32", [4]),
    }
    root = make_lerobot(tmp_path / "suturing", features, lengths=(5, 3))
    assert main(["openloop", root, "--lerobot", "--policy", "zero", "--policy", "mean-action"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "suturing: 2 episodes, action dim 3"
    rows = [line.split()[:3] for line in lines[3:5]]  # policy, episodes, errors
    assert rows == [["zero", "2", "0"], ["mean-action", "2", "0"]]
    code = main(
        ["openloop", root, "--lerobot", "--action", "action.joint_positions", "--policy", "zero",
         "--json"]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)[0]
    assert summary["dataset"] == "suturing" and summary["episodes"] == 2
    expected = [np.abs(numbers(features, "action.joint_positions", i, n)).mean()
                for i, n in enumerate((5, 3))]
    assert summary["mae"]["mean"] == pytest.approx(np.mean(expected))
    assert main(["openloop", root, "--policy", "zero"]) == 1  # --lerobot was not given
    assert "looks like a LeRobot dataset" in capsys.readouterr().err
