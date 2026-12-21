import json
import os

import numpy as np
import pytest

import surgkit
from surgkit.eval import evaluate, rollout, stats
from surgkit.frameworks.baselines import FunctionPolicy, OraclePolicy, RandomPolicy, ZeroPolicy


def test_toy_env_follows_the_contract(toy_env):
    obs, info = toy_env.reset(seed=1)
    surgkit.check_obs(obs, toy_env.spec)
    again, _ = toy_env.reset(seed=1)
    assert np.array_equal(obs["state"]["goal_position"], again["state"]["goal_position"])
    other, _ = toy_env.reset(seed=2)
    assert not np.array_equal(obs["state"]["goal_position"], other["state"]["goal_position"])
    obs, reward, terminated, truncated, info = toy_env.step(toy_env.spec.action.zeros())
    surgkit.check_obs(obs, toy_env.spec)
    assert reward == -1.0 and not terminated and info["success"] is False
    assert toy_env.render().shape == (96, 96, 3)


@pytest.mark.parametrize("task", ["toy/Reach-v0", "toy/PickLift-v0"])
def test_baselines_bracket_performance(task):
    env = surgkit.make(task)
    oracle = evaluate(env, OraclePolicy(), episodes=15).summary()
    random = evaluate(env, RandomPolicy(seed=0), episodes=15).summary()
    zero = evaluate(env, ZeroPolicy(), episodes=15).summary()
    assert oracle["success_rate"] == 1.0
    assert random["success_rate"] < 0.3 and zero["success_rate"] == 0.0
    assert oracle["length"]["mean"] < random["length"]["mean"]
    assert oracle["metrics"]["distance"]["mean"] < 0.05


def test_rollout_is_reproducible_and_seeds_differ(toy_env):
    policy = RandomPolicy(seed=5)
    policy.bind(toy_env)
    a = rollout(toy_env, policy, seed=3)
    policy = RandomPolicy(seed=5)
    policy.bind(toy_env)
    b = rollout(toy_env, policy, seed=3)
    assert a.episode_return == b.episode_return and a.metrics == b.metrics
    c = rollout(toy_env, policy, seed=4)
    assert c.metrics != a.metrics


def test_action_chunks_are_executed_open_loop(toy_env):
    calls = []

    def chunked(obs):
        calls.append(1)
        return np.zeros((8, 4))  # a chunk of 8 future actions; holding still never ends the episode

    policy = FunctionPolicy(chunked)
    policy.bind(toy_env)
    result = rollout(toy_env, policy, seed=0, max_steps=16)
    assert result.policy_calls == len(calls) == 2  # 16 steps / chunk of 8
    calls.clear()
    result = rollout(toy_env, policy, seed=0, max_steps=16, n_action_steps=2)
    assert result.policy_calls == 8  # re-planned every 2 steps


def test_wrong_action_shape_is_reported_with_both_sides(toy_env):
    policy = FunctionPolicy(lambda obs: np.zeros(7))
    policy.bind(toy_env)
    with pytest.raises(ValueError, match=r"shape \(1, 7\).*toy/Reach-v0 expects \(4,\)"):
        rollout(toy_env, policy, seed=0)


def test_max_steps_truncates(toy_env):
    policy = ZeroPolicy()
    policy.bind(toy_env)
    result = rollout(toy_env, policy, seed=0, max_steps=5)
    assert result.length == 5 and result.truncated and not result.terminated
    assert result.success is False and result.success_ever is False


def test_success_unknown_is_not_counted_as_failure():
    class NoFlag(surgkit.Wrapper):
        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            info.pop("success")
            return obs, reward, terminated, truncated, info

        def reset(self, *, seed=None, options=None):
            obs, info = self.env.reset(seed=seed, options=options)
            return obs, {}

    env = NoFlag(surgkit.make("toy/Reach-v0"))
    summary = evaluate(env, OraclePolicy(), episodes=3).summary()
    assert summary["success_rate"] is None
    assert summary["episodes"] == 3


def test_errors_are_kept_apart_from_failures(toy_env):
    state = {"n": 0}

    def flaky(obs):
        state["n"] += 1
        if state["n"] == 2:
            raise RuntimeError("model crashed")
        return toy_env.oracle_action()

    with pytest.raises(RuntimeError):
        evaluate(toy_env, FunctionPolicy(flaky), episodes=2)
    state["n"] = 0
    report = evaluate(toy_env, FunctionPolicy(flaky), episodes=3, stop_on_error=False)
    summary = report.summary()
    assert summary["errors"] == 1 and summary["episodes"] == 2
    assert "model crashed" in report.episodes[0].error
    assert summary["success_rate"] == 1.0  # of the episodes that ran


def test_recording_writes_trajectory_and_video(toy_env, tmp_path):
    evaluate(toy_env, OraclePolicy(), episodes=2, record_dir=str(tmp_path), record_episodes=1)
    files = sorted(os.listdir(tmp_path))
    assert len(files) == 2 and files[1].endswith(".npz")
    assert files[0].endswith((".gif", ".mp4"))
    data = np.load(tmp_path / files[1])
    steps = data["actions"].shape[0]
    assert data["actions"].shape == (steps, 4) and data["rewards"].shape == (steps,)
    assert data["state.tip_position"].shape == (steps + 1, 3)  # includes the reset observation


def test_report_jsonl_round_trip(toy_env, tmp_path):
    report = evaluate(toy_env, OraclePolicy(), episodes=2)
    path = tmp_path / "out" / "r.jsonl"
    report.to_jsonl(str(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [surgkit.EpisodeResult.from_dict(r) for r in rows] == report.episodes


def test_oracle_needs_the_environment(toy_env):
    with pytest.raises(surgkit.SurgKitError, match="needs the environment itself"):
        OraclePolicy().bind_spec(toy_env.spec)
    with pytest.raises(surgkit.SurgKitError, match="bound"):
        RandomPolicy().act({})


# -- statistics ---------------------------------------------------------------


def test_wilson_interval_known_values():
    low, high = stats.wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3) and high == pytest.approx(0.9433, abs=1e-3)
    low, high = stats.wilson_interval(0, 20)
    assert low == 0.0 and high == pytest.approx(0.1611, abs=1e-3)
    assert stats.wilson_interval(20, 20)[1] == 1.0
    assert stats.wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        stats.wilson_interval(3, 2)


def test_wilson_interval_has_nominal_coverage():
    rng = np.random.default_rng(0)
    p, n, hits = 0.3, 40, 0
    for _ in range(2000):
        k = rng.binomial(n, p)
        low, high = stats.wilson_interval(int(k), n)
        hits += low <= p <= high
    assert 0.93 <= hits / 2000 <= 0.98


def test_bootstrap_ci_brackets_the_mean():
    data = np.random.default_rng(1).normal(5.0, 2.0, 200)
    low, high = stats.bootstrap_ci(data)
    assert low < data.mean() < high
    assert high - low == pytest.approx(4 * 2.0 / np.sqrt(200), rel=0.25)
    assert stats.bootstrap_ci([3.0]) == (3.0, 3.0)
    assert all(np.isnan(v) for v in stats.bootstrap_ci([]))
    median = stats.bootstrap_ci(data, statistic=np.median, n_boot=500)
    assert median[0] < np.median(data) < median[1]


def test_mcnemar_exact_known_values():
    a = [True] * 10 + [False] * 10
    b = [True] * 10 + [True] * 2 + [False] * 8
    result = stats.mcnemar_exact(a, b)
    assert (result["a_only"], result["b_only"]) == (0, 2)
    assert result["p_value"] == pytest.approx(0.5)  # 2 * (1/4)
    a = [True] * 9 + [False]
    b = [False] * 9 + [False]
    assert stats.mcnemar_exact(a, b)["p_value"] == pytest.approx(2 * 0.5 ** 9)
    assert stats.mcnemar_exact([True, False], [True, False])["p_value"] == 1.0
    with pytest.raises(ValueError):
        stats.mcnemar_exact([True], [True, False])


def test_paired_bootstrap_detects_and_rejects():
    rng = np.random.default_rng(2)
    base = rng.normal(0, 1, 100)
    better = stats.paired_bootstrap(base + 0.5 + rng.normal(0, 0.1, 100), base)
    assert better["difference"] == pytest.approx(0.5, abs=0.05)
    assert better["low"] > 0 and better["p_value"] < 0.01
    same = stats.paired_bootstrap(base + rng.normal(0, 0.1, 100), base)
    assert same["low"] < 0 < same["high"] and same["p_value"] > 0.05
    with pytest.raises(ValueError):
        stats.paired_bootstrap([1.0], [1.0, 2.0])


def test_holm_adjustment():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5]) == [0.5]
    assert stats.holm([0.9, 0.9]) == [1.0, 1.0]
    assert stats.holm([]) == []


def test_summarize_ignores_missing_and_non_finite():
    out = stats.summarize([1.0, None, float("nan"), 3.0])
    assert out["n"] == 2 and out["mean"] == 2.0
    assert stats.summarize([])["mean"] is None
