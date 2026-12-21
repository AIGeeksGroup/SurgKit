import json
import math
import os

import numpy as np
import pytest

import surgkit
from surgkit import data
from surgkit.cli import main
from surgkit.eval import OpenLoopReport, evaluate_open_loop, hold_policy, mean_action_policy
from surgkit.frameworks.base import Policy
from surgkit.frameworks.baselines import FunctionPolicy
from surgkit.types import ActionSpec, EnvSpec

SUMMARY_KEYS = {
    "dataset", "policy", "episodes", "errors", "queries", "mae", "rmse", "cosine", "fields",
    "horizon", "metrics", "metrics_horizon", "policy_ms_per_call",
}


@pytest.fixture
def demos(toy_env, tmp_path):
    """Three expert episodes of toy/Reach-v0, of different lengths; the jaw action is always 1."""
    out = str(tmp_path / "demos")
    return data.collect(toy_env, surgkit.load("oracle"), out, episodes=3, base_seed=5)


class Replay(Policy):
    """Plays back a dataset's own actions, optionally as chunks and with a known error.

    It counts its queries instead of looking at the observation, so the episodes must be
    evaluated in dataset order with the stride it was told.  Chunks reach past the end of
    an episode; those actions are far off, so a score that included them would show.
    """

    name = "replay"

    def __init__(self, dataset, stride=1, chunk=None, offset=0.0, drift=0.0):
        self.recorded = [np.array(e.actions, dtype=np.float64) for e in dataset]
        self.stride, self.chunk, self.offset, self.drift = stride, chunk, offset, drift
        self.episode, self.t = -1, 0

    def reset(self):
        self.episode += 1
        self.t = 0

    def act(self, obs):
        recorded = self.recorded[self.episode]
        t = self.t
        self.t += self.stride
        if self.chunk is None:
            return recorded[t] + self.offset
        steps = np.arange(t, t + self.chunk)
        future = recorded[np.minimum(steps, len(recorded) - 1)] + self.offset
        future += self.drift * np.arange(self.chunk)[:, None]  # worse the further ahead
        future[steps >= len(recorded)] = 1e6
        return future


def crashing_in_episode(number):
    """A policy that holds still, except that it raises in the episode with that number."""
    state = {"episode": 0}

    def reset():
        state["episode"] += 1

    def act(obs):
        if state["episode"] == number:
            raise RuntimeError("model crashed")
        return np.zeros(4)

    return FunctionPolicy(act, reset)


def test_replaying_the_recorded_actions_scores_zero_error(demos):
    report = evaluate_open_loop(Replay(demos), demos)
    assert len(report.episodes) == 3
    for i, (result, episode) in enumerate(zip(report.episodes, demos)):
        assert (result.dataset, result.policy, result.index) == ("demos", "replay", i)
        assert result.error is None
        assert result.mae == 0.0 and result.rmse == 0.0
        assert result.cosine == pytest.approx(1.0)
        assert result.queries == result.steps == len(episode)
        assert result.fields == {"delta_position": 0.0, "jaw": 0.0}
        assert result.horizon == [0.0]
        assert result.policy_time_s >= 0.0
    summary = report.summary()
    assert summary["mae"]["mean"] == 0.0 and summary["rmse"]["mean"] == 0.0
    assert summary["episodes"] == 3 and summary["errors"] == 0
    assert summary["queries"] == sum(len(e) for e in demos)


def test_reference_policies_give_finite_errors_and_mean_action_beats_zero(demos):
    assert np.abs(demos.mean_action()).max() > 0.5  # the recorded actions do not average out
    summaries = {}
    for policy in (surgkit.load("zero"), surgkit.load("random"), mean_action_policy(demos)):
        report = evaluate_open_loop(policy, demos)
        assert all(e.error is None for e in report.episodes)
        summaries[policy.name] = report.summary()
    assert set(summaries) == {"zero", "random", "mean-action"}
    for name, summary in summaries.items():
        assert summary["policy"] == name and summary["episodes"] == 3
        for metric in ("mae", "rmse"):
            assert math.isfinite(summary[metric]["mean"]) and summary[metric]["mean"] > 0
            assert summary[metric]["low"] <= summary[metric]["mean"] <= summary[metric]["high"]
    assert summaries["mean-action"]["mae"]["mean"] <= summaries["zero"]["mae"]["mean"]
    assert summaries["mean-action"]["rmse"]["mean"] <= summaries["zero"]["rmse"]["mean"]
    assert summaries["mean-action"]["fields"]["jaw"] == pytest.approx(0.0, abs=1e-6)
    assert summaries["zero"]["cosine"] is None  # a zero vector has no direction
    assert -1.0 <= summaries["random"]["cosine"]["mean"] <= 1.0
    assert summaries["mean-action"]["cosine"]["mean"] > summaries["random"]["cosine"]["mean"]


def test_zero_policy_error_is_the_magnitude_of_the_recorded_actions(demos):
    report = evaluate_open_loop(surgkit.load("zero"), demos)
    maes = []
    for result, episode in zip(report.episodes, demos):
        recorded = episode.actions.astype(np.float64)
        maes.append(np.abs(recorded).mean())
        assert result.mae == pytest.approx(maes[-1])
        assert result.rmse == pytest.approx(np.sqrt((recorded ** 2).mean()))
        assert result.fields["delta_position"] == pytest.approx(np.abs(recorded[:, :3]).mean())
        assert result.fields["jaw"] == pytest.approx(1.0)
        assert result.horizon == pytest.approx([maes[-1]])
    summary = report.summary()
    # Episodes are the unit: the mean of the episode means, not the mean over all steps.
    assert len({len(e) for e in demos}) == 3
    assert summary["mae"]["mean"] == pytest.approx(np.mean(maes))
    assert summary["mae"]["n"] == 3 and summary["mae"]["std"] == pytest.approx(np.std(maes, ddof=1))
    assert summary["fields"]["jaw"] == pytest.approx(1.0)
    assert summary["horizon"] == pytest.approx([np.mean(maes)])


def test_mean_action_policy_outputs_the_dataset_mean(demos):
    policy = mean_action_policy(demos)
    assert policy.name == "mean-action"
    assert np.array_equal(policy.act({}), demos.mean_action())
    first = mean_action_policy(demos, episodes=1)
    assert np.allclose(first.act({}), demos[0].actions.mean(axis=0))
    assert not np.allclose(first.act({}), policy.act({}))
    report = evaluate_open_loop(policy, demos)
    for result, episode in zip(report.episodes, demos):
        error = np.abs(episode.actions.astype(np.float64) - demos.mean_action())
        assert result.mae == pytest.approx(error.mean())


def test_stride_sets_the_steps_between_queries(demos):
    report = evaluate_open_loop(surgkit.load("zero"), demos, stride=3)
    for result, episode in zip(report.episodes, demos):
        assert result.queries == result.steps == math.ceil(len(episode) / 3)
        assert result.mae == pytest.approx(np.abs(episode.actions[::3]).mean())
    whole = evaluate_open_loop(Replay(demos, stride=100), demos, stride=100)
    assert [e.queries for e in whole.episodes] == [1, 1, 1]
    assert whole.summary()["mae"]["mean"] == 0.0
    for stride in (0, -2):
        with pytest.raises(ValueError, match="stride must be at least 1"):
            evaluate_open_loop(surgkit.load("zero"), demos, stride=stride)


def test_chunks_are_scored_up_to_the_horizon_and_the_end_of_the_episode(demos):
    lengths = [len(e) for e in demos]
    report = evaluate_open_loop(Replay(demos, stride=4, chunk=6), demos, stride=4)
    for result, length in zip(report.episodes, lengths):
        assert result.queries == math.ceil(length / 4)
        assert result.steps == sum(min(6, length - t) for t in range(0, length, 4))
        assert result.mae == 0.0  # nothing past the last recorded action was compared
        assert len(result.horizon) == min(6, length)
    capped = evaluate_open_loop(Replay(demos, stride=4, chunk=6), demos, stride=4, horizon=2)
    for result, length in zip(capped.episodes, lengths):
        assert result.steps == sum(min(2, length - t) for t in range(0, length, 4))
        assert result.mae == 0.0 and len(result.horizon) == 2
    assert capped.summary()["horizon"] == [0.0, 0.0]
    generous = evaluate_open_loop(Replay(demos, stride=4, chunk=6), demos, stride=4, horizon=50)
    assert [e.steps for e in generous.episodes] == [e.steps for e in report.episodes]


def test_errors_are_reported_per_action_field(demos):
    offset = np.array([0.1, 0.1, 0.1, -0.5])
    report = evaluate_open_loop(Replay(demos, offset=offset), demos)
    for result in report.episodes:
        assert result.fields == pytest.approx({"delta_position": 0.1, "jaw": 0.5})
        assert result.mae == pytest.approx(0.2)  # (3 * 0.1 + 0.5) / 4
        assert result.rmse == pytest.approx(math.sqrt((3 * 0.01 + 0.25) / 4))
    assert report.summary()["fields"] == pytest.approx({"delta_position": 0.1, "jaw": 0.5})


def test_error_is_reported_by_steps_ahead(demos):
    policy = Replay(demos, stride=4, chunk=4, drift=0.1)
    report = evaluate_open_loop(policy, demos, stride=4)
    for result in report.episodes:
        assert result.horizon == pytest.approx([0.0, 0.1, 0.2, 0.3])
    summary = report.summary()
    assert summary["horizon"] == pytest.approx([0.0, 0.1, 0.2, 0.3])
    assert summary["mae"]["mean"] > 0.0


def test_policy_errors_stop_the_evaluation_unless_asked_to_continue(demos):
    with pytest.raises(RuntimeError, match="model crashed"):
        evaluate_open_loop(crashing_in_episode(2), demos)
    report = evaluate_open_loop(crashing_in_episode(2), demos, stop_on_error=False)
    assert [e.error is None for e in report.episodes] == [True, False, True]
    failed = report.episodes[1]
    assert failed.error.startswith("RuntimeError: model crashed\n") and "Traceback" in failed.error
    assert (failed.index, failed.steps, failed.queries, failed.mae) == (1, 0, 0, None)
    assert report.completed == [report.episodes[0], report.episodes[2]]
    summary = report.summary()
    assert summary["errors"] == 1 and summary["episodes"] == 2
    assert summary["mae"]["n"] == 2 and summary["queries"] == len(demos[0]) + len(demos[2])


def test_an_episode_that_cannot_be_opened_is_an_error_like_any_other(demos):
    class Broken:
        spec, name = demos.spec, "broken"

        def __len__(self):
            return 2

        def __getitem__(self, i):
            if i == 1:
                raise surgkit.SurgKitError("cannot read episode 1")
            return demos[i]

    with pytest.raises(surgkit.SurgKitError, match="cannot read episode 1"):
        evaluate_open_loop(surgkit.load("zero"), Broken())
    report = evaluate_open_loop(surgkit.load("zero"), Broken(), stop_on_error=False)
    assert [e.error is None for e in report.episodes] == [True, False]
    assert report.episodes[1].index == 1 and "cannot read episode 1" in report.episodes[1].error


def test_stride_and_horizon_must_be_positive(demos):
    for kwargs in ({"stride": 0}, {"horizon": 0}, {"horizon": -1}):
        with pytest.raises(ValueError, match="must be at least 1"):
            evaluate_open_loop(surgkit.load("zero"), demos, **kwargs)


def test_wrong_action_shape_is_reported_with_both_sides(demos):
    policy = FunctionPolicy(lambda obs: np.zeros(7))
    with pytest.raises(ValueError, match=r"shape \(1, 7\), but demos records \(4,\) actions"):
        evaluate_open_loop(policy, demos, policy_name="wide")
    report = evaluate_open_loop(policy, demos, stop_on_error=False)
    assert all(e.error.startswith("ValueError: policy") for e in report.episodes)
    assert report.summary()["errors"] == 3 and report.summary()["mae"] is None


def test_on_episode_is_called_with_each_result_in_order(demos):
    seen = []
    report = evaluate_open_loop(surgkit.load("zero"), demos, on_episode=seen.append)
    assert len(seen) == 3 and all(a is b for a, b in zip(seen, report.episodes))
    assert [e.index for e in seen] == [0, 1, 2]
    seen.clear()
    evaluate_open_loop(crashing_in_episode(1), demos, stop_on_error=False, on_episode=seen.append)
    assert [e.error is None for e in seen] == [False, True, True]  # failures are passed on too


def test_episodes_are_selected_by_position_and_the_policy_can_be_named(demos):
    report = evaluate_open_loop(surgkit.load("zero"), demos, episodes=[2, 0], policy_name="still")
    assert [e.index for e in report.episodes] == [2, 0]
    assert [e.steps for e in report.episodes] == [len(demos[2]), len(demos[0])]
    assert {e.policy for e in report.episodes} == {"still"}
    assert report.summary()["policy"] == "still" and report.summary()["episodes"] == 2
    unnamed = evaluate_open_loop(FunctionPolicy(lambda obs: np.zeros(4)), demos, episodes=[1])
    assert unnamed.episodes[0].policy == "FunctionPolicy"
    assert evaluate_open_loop(surgkit.load("zero"), demos, episodes=[]).episodes == []


def test_open_loop_needs_only_the_spec_so_the_oracle_cannot_be_scored(demos):
    with pytest.raises(surgkit.SurgKitError, match="needs the environment itself"):
        evaluate_open_loop(surgkit.load("oracle"), demos)


def test_open_loop_runs_on_actions_alone_without_bounds():
    rng = np.random.default_rng(3)
    recorded = [rng.normal(2.0, 1.0, (n, 5)).astype(np.float32) for n in (6, 4)]
    spec = EnvSpec(
        id="real/recording", simulator="real", task="recording",
        action=ActionSpec.box(5, -np.inf, np.inf),
    )

    def make(i, actions):
        return lambda: data.Episode(lambda: {"action": actions}, index=i)

    dataset = data.Dataset(spec, [make(i, a) for i, a in enumerate(recorded)])
    for policy in (surgkit.load("zero"), surgkit.load("random"), mean_action_policy(dataset)):
        summary = evaluate_open_loop(policy, dataset).summary()
        assert summary["dataset"] == "real/recording" and summary["errors"] == 0
        assert math.isfinite(summary["mae"]["mean"]) and math.isfinite(summary["rmse"]["mean"])
        assert summary["fields"] == {}  # the action has no named fields


def pose_dataset(lengths=(12, 9)):
    """Absolute-pose recordings: xyz, a unit quaternion and a gripper, with the pose also as state."""
    rng = np.random.default_rng(7)
    spec = EnvSpec(
        id="real/poses", simulator="real", task="poses", action=ActionSpec.box(8, -np.inf, np.inf)
    )
    episodes = []
    for n in lengths:
        xyz = np.cumsum(rng.normal(0, 0.01, (n + 1, 3)), axis=0)
        quat = rng.normal(0, 1, (n + 1, 4))
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        pose = np.concatenate([xyz, quat, rng.uniform(0, 1, (n + 1, 1))], axis=1).astype(np.float32)
        episodes.append({"action": pose[1:], "state.pose": pose[:-1]})  # the action is the next pose

    def make(i, arrays):
        return lambda: data.Episode(lambda: arrays, index=i)

    return data.Dataset(spec, [make(i, a) for i, a in enumerate(episodes)]), episodes


POSE_METRICS = {"position": ["position", 0, 3], "rotation": ["quaternion", 3, 7], "gripper": ["scalar", 7, 8]}


def test_a_single_action_is_held_over_the_horizon():
    dataset, episodes = pose_dataset()
    once = evaluate_open_loop(hold_policy("pose"), dataset, stride=4)
    held = evaluate_open_loop(hold_policy("pose"), dataset, stride=4, horizon=5)
    for result, arrays in zip(held.episodes, episodes):
        n = len(arrays["action"])
        starts = range(0, n, 4)
        assert result.queries == len(starts)
        assert result.steps == sum(min(5, n - t) for t in starts)       # as a 5-step chunk would be
        expected = np.concatenate(
            [np.abs(arrays["state.pose"][t] - arrays["action"][t : t + 5]) for t in starts]
        )
        assert result.mae == pytest.approx(expected.mean(), rel=1e-6)
        assert len(result.horizon) == 5
    assert [e.steps for e in once.episodes] == [e.queries for e in once.episodes]  # without: one step


def test_hold_policy_outputs_the_named_states_and_says_what_is_missing():
    dataset, episodes = pose_dataset()
    obs = dataset[0].obs(3)
    assert np.array_equal(hold_policy("pose").act(obs), episodes[0]["state.pose"][3])
    assert hold_policy(["pose", "pose"]).act(obs).shape == (16,)
    assert hold_policy("pose").name == "hold"
    with pytest.raises(KeyError, match="no state .'joints'. .it has .'pose'"):
        evaluate_open_loop(hold_policy("joints"), dataset)


def test_metrics_are_in_physical_units():
    dataset, episodes = pose_dataset()

    class Off(Policy):
        """The recorded action, 3 cm off, turned 90 degrees about x, sign-flipped, gripper +0.25."""

        name = "off"

        def reset(self):
            self.t = 0
            self.episode = getattr(self, "episode", -1) + 1

        def act(self, obs):
            a = np.array(episodes[self.episode]["action"][self.t], dtype=np.float64)
            self.t += 1
            w, x, y, z = a[3:7]
            c = np.sqrt(0.5)                                   # q * (c, c, 0, 0)
            turned = np.array([c * (w - x), c * (w + x), c * (y + z), c * (z - y)])
            return np.concatenate([a[:3] + [0.0, 0.03, 0.0], -turned, [a[7] + 0.25]])

    report = evaluate_open_loop(Off(), dataset, metrics=POSE_METRICS)
    for result in report.episodes:
        assert result.metrics["position"] == pytest.approx(0.03, rel=1e-4)
        assert result.metrics["rotation"] == pytest.approx(90.0, abs=0.05)
        assert result.metrics["gripper"] == pytest.approx(0.25, rel=1e-4)
        assert result.metrics_horizon["rotation"] == pytest.approx([90.0], abs=0.05)
    summary = report.summary()
    assert set(summary["metrics"]) == set(POSE_METRICS)
    assert summary["metrics"]["position"]["mean"] == pytest.approx(0.03, rel=1e-4)
    assert summary["metrics_horizon"]["gripper"] == pytest.approx([0.25], rel=1e-4)
    exact = evaluate_open_loop(Replay(dataset), dataset, metrics=POSE_METRICS).summary()
    assert [exact["metrics"][name]["mean"] for name in sorted(POSE_METRICS)] == pytest.approx([0, 0, 0], abs=0.05)


def test_metrics_are_checked_before_anything_runs():
    dataset, _ = pose_dataset()
    for metrics, message in (
        ({"p": ["distance", 0, 3]}, "unknown kind 'distance'"),
        ({"p": ["position", 6, 9]}, "not a valid position slice of a 8-dimensional"),
        ({"r": ["quaternion", 3, 6]}, "not a valid quaternion slice"),
        ({"p": "position"}, "must be .kind, start, stop."),
    ):
        with pytest.raises(ValueError, match=message):
            evaluate_open_loop(surgkit.load("zero"), dataset, metrics=metrics)


def test_chunk_offsets_say_which_steps_a_chunk_applies_to():
    dataset, episodes = pose_dataset()

    class Later(Policy):
        """Returns the actions recorded 1, 3 and 5 steps after the observation."""

        name = "later"
        action_offsets = [1, 3, 5]

        def reset(self):
            self.t = 0
            self.episode = getattr(self, "episode", -1) + 1

        def act(self, obs):
            recorded = episodes[self.episode]["action"]
            when = np.minimum(self.t + np.array(self.action_offsets), len(recorded) - 1)
            self.t += 2
            return recorded[when]

    report = evaluate_open_loop(Later(), dataset, stride=2)
    assert [e.mae for e in report.episodes] == [0.0, 0.0]
    n = len(episodes[0]["action"])
    assert report.episodes[0].steps == sum(sum(t + k < n for k in (1, 3, 5)) for t in range(0, n, 2))
    naive = evaluate_open_loop(Later(), dataset, stride=2, offsets=[0, 1, 2])
    assert min(e.mae for e in naive.episodes) > 0             # scored on the wrong steps
    # A reference is held on the model's steps when told its offsets.
    hold = evaluate_open_loop(hold_policy("pose"), dataset, stride=2, horizon=3, offsets=[1, 3, 5])
    assert hold.episodes[0].steps == report.episodes[0].steps
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_open_loop(Later(), dataset, offsets=[-1, 0])


def test_cli_openloop_hold_and_metrics(demos, capsys):
    path = demos.info["path"]
    arguments = ["openloop", path, "--policy", "hold", "--policy", "zero", "--horizon", "2"]
    metrics = '{"xyz": ["position", 0, 3], "jaw": ["scalar", 3, 4]}'
    # Not a meaningful reference here (the toy actions are relative); it exercises the plumbing.
    assert main([*arguments, "--hold-state", "goal_position", "--metrics", metrics, "--json"]) == 0
    hold, zero = json.loads(capsys.readouterr().out)
    assert (hold["policy"], zero["policy"]) == ("hold", "zero")
    assert hold["errors"] == 3 and hold["metrics"] == {}      # 3 numbers for a 4-dimensional action
    assert set(zero["metrics"]) == {"xyz", "jaw"} and zero["metrics"]["jaw"]["mean"] == pytest.approx(1.0)
    assert zero["queries"] * 2 >= sum(len(e) for e in demos) >= zero["queries"]
    assert main([*arguments[:-4], "--policy", "zero", "--metrics", metrics]) == 0
    assert "Error in physical units" in capsys.readouterr().out
    assert main([*arguments, "--metrics", '{"xyz": ["position", 0, 9]}']) == 1
    assert "not a valid position slice" in capsys.readouterr().err


def test_summary_has_the_documented_keys(demos):
    summary = evaluate_open_loop(surgkit.load("random"), demos).summary()
    assert set(summary) == SUMMARY_KEYS
    assert (summary["dataset"], summary["policy"]) == ("demos", "random")
    for metric in ("mae", "rmse", "cosine"):
        assert set(summary[metric]) == {"n", "mean", "std", "low", "high"}
    assert set(summary["fields"]) == {"delta_position", "jaw"}
    assert len(summary["horizon"]) == 1
    assert summary["policy_ms_per_call"] >= 0.0
    json.dumps(summary)  # plain numbers, lists and dicts only
    narrow = evaluate_open_loop(surgkit.load("random"), demos).summary(confidence=0.5)["mae"]
    assert narrow["mean"] == summary["mae"]["mean"]
    assert narrow["high"] - narrow["low"] < summary["mae"]["high"] - summary["mae"]["low"]


def test_summary_of_nothing_is_empty_not_an_error():
    summary = OpenLoopReport([]).summary()
    assert set(summary) == SUMMARY_KEYS
    assert (summary["dataset"], summary["policy"]) == ("", "")
    assert summary["episodes"] == summary["errors"] == summary["queries"] == 0
    assert summary["mae"] is None and summary["rmse"] is None and summary["cosine"] is None
    assert summary["fields"] == {} and summary["horizon"] == []
    assert summary["policy_ms_per_call"] is None


def test_report_jsonl_is_one_json_object_per_episode(demos, tmp_path):
    report = evaluate_open_loop(crashing_in_episode(3), demos, stop_on_error=False)
    path = tmp_path / "r.jsonl"
    report.to_jsonl(str(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [e.to_dict() for e in report.episodes]
    assert [row["index"] for row in rows] == [0, 1, 2]
    assert rows[0]["mae"] == report.episodes[0].mae and rows[0]["fields"]["jaw"] == 1.0
    assert rows[2]["mae"] is None and "model crashed" in rows[2]["error"]
    report.to_jsonl(str(path))  # a second report is appended, as for closed-loop results
    assert len(path.read_text().splitlines()) == 6


def test_report_jsonl_creates_the_directory(demos, tmp_path):
    report = evaluate_open_loop(surgkit.load("zero"), demos)
    path = tmp_path / "out" / "r.jsonl"
    report.to_jsonl(str(path))
    assert len(path.read_text().splitlines()) == 3


# -- command line -------------------------------------------------------------


def test_cli_collect_writes_a_dataset(capsys, tmp_path):
    out = tmp_path / "demos"
    code = main(["collect", "toy/Reach-v0", "--out", str(out), "--episodes", "2", "--seed", "3"])
    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    for i, line in enumerate(lines[:2]):
        assert line.startswith("seed {}: ".format(3 + i)) and "success=True" in line
        assert line.endswith("-> episode_00000{}.npz".format(i))
    assert lines[2] == "2 episodes in {}".format(os.path.abspath(str(out)))
    dataset = data.load(str(out))
    assert len(dataset) == 2 and dataset.info["policy"] == "oracle"
    assert [e.meta["seed"] for e in dataset] == [3, 4]
    assert dataset[0].frames("scene").shape[1:] == (96, 96, 3)


def test_cli_collect_options(capsys, tmp_path):
    out = str(tmp_path / "demos")
    base = ["collect", "toy/PickLift-v0", "--out", out]
    assert main(base + ["--episodes", "1", "--env-kwargs", '{"image_size": 32}']) == 0
    assert data.load(out).spec.images["scene"].shape == (32, 32, 3)
    capsys.readouterr()
    assert main(base + ["--episodes", "1"]) == 1  # the directory is taken
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "already holds a dataset" in err
    assert "Traceback" not in err
    code = main(
        base + ["--overwrite", "--policy", "zero", "--episodes", "2", "--max-steps", "4",
                "--no-images"]
    )
    assert code == 0
    assert capsys.readouterr().out.count("4 steps, success=False") == 2
    dataset = data.load(out)
    assert dataset.info["policy"] == "zero" and dataset.spec.images == {}
    assert [len(e) for e in dataset] == [4, 4]
    code = main(
        base + ["--overwrite", "--policy", "zero", "--episodes", "1", "--max-steps", "2",
                "--only-successful"]
    )
    captured = capsys.readouterr()
    assert code == 1 and "only 0 of 1 episodes succeeded in 5 attempts" in captured.err
    assert captured.out.count("not successful, discarded") == 5


def test_cli_openloop_prints_a_table(demos, capsys):
    path = demos.info["path"]
    code = main(
        ["openloop", path, "--policy", "zero", "--policy", "random", "--policy", "mean-action"]
    )
    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "demos: 3 episodes, action dim 4"
    assert lines[1].split("  ")[0] == "policy" and "MAE [95% CI]" in lines[1]
    assert lines[1].split()[-3:] == ["RMSE", "cosine", "ms/call"]
    assert set(lines[2]) == {"-", " "}
    rows = [line.split() for line in lines[3:6]]
    assert [row[:3] for row in rows] == [
        ["zero", "3", "0"], ["random", "3", "0"], ["mean-action", "3", "0"]
    ]
    zero = evaluate_open_loop(surgkit.load("zero"), demos).summary()
    assert rows[0][3] == "{:.4g}".format(zero["mae"]["mean"])
    assert rows[0][4:6] == [
        "[{:.4g},".format(zero["mae"]["low"]), "{:.4g}]".format(zero["mae"]["high"])
    ]
    assert rows[0][6] == "{:.4g}".format(zero["rmse"]["mean"]) and rows[0][7] == "-"  # no cosine
    section = lines.index("MAE per action field")
    assert lines[section + 1].split() == ["policy", "delta_position", "jaw"]
    assert lines[section + 3].split()[0] == "zero" and lines[section + 3].split()[2] == "1"
    assert "raised errors" not in "\n".join(lines)


def test_cli_openloop_json_is_parseable(demos, capsys):
    path = demos.info["path"]
    code = main(
        ["openloop", path, "--policy", "zero", "--policy", "mean-action", "--episodes", "2",
         "--stride", "2", "--json"]
    )
    assert code == 0
    summaries = json.loads(capsys.readouterr().out)
    assert [s["policy"] for s in summaries] == ["zero", "mean-action"]
    for summary in summaries:
        assert set(summary) == SUMMARY_KEYS
        assert summary["dataset"] == "demos" and summary["episodes"] == 2
        assert summary["queries"] == sum(math.ceil(len(demos[i]) / 2) for i in range(2))
    expected = evaluate_open_loop(surgkit.load("zero"), demos, stride=2, episodes=[0, 1]).summary()
    assert summaries[0]["mae"] == expected["mae"] and summaries[0]["cosine"] is None


def test_cli_openloop_out_appends_every_episode_of_every_policy(demos, capsys, tmp_path):
    out_file = tmp_path / "r.jsonl"
    code = main(
        ["openloop", demos.info["path"], "--policy", "zero", "--policy", "random",
         "--out", str(out_file)]
    )
    assert code == 0
    rows = [json.loads(line) for line in out_file.read_text().splitlines()]
    assert [(r["policy"], r["index"]) for r in rows] == [
        (name, i) for name in ("zero", "random") for i in range(3)
    ]
    assert all(r["error"] is None and r["steps"] == len(demos[r["index"]]) for r in rows)
    assert "zero" in capsys.readouterr().out  # the table is still printed


def test_cli_openloop_counts_unreadable_episodes_as_errors(demos, capsys, tmp_path):
    os.remove(os.path.join(demos.info["path"], "episode_000001.npz"))
    out_file = tmp_path / "r.jsonl"
    assert main(["openloop", demos.info["path"], "--policy", "zero", "--out", str(out_file)]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[3].split()[:3] == ["zero", "2", "1"]
    assert "some episodes raised errors; rerun with --out FILE to see them" in out
    rows = [json.loads(line) for line in out_file.read_text().splitlines()]
    assert [r["error"] is None for r in rows] == [True, False, True]
    assert "episode_000001.npz" in rows[1]["error"]


def test_cli_openloop_errors_are_one_line(demos, capsys, tmp_path):
    assert main(["openloop", str(tmp_path / "nothing"), "--policy", "zero"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "is not a SurgKit dataset" in err
    assert main(["openloop", demos.info["path"], "--policy", "oracle"]) == 1
    err = capsys.readouterr().err
    assert "needs the environment itself" in err and "Traceback" not in err
    with pytest.raises(SystemExit):
        main(["openloop", demos.info["path"]])  # --policy is required
