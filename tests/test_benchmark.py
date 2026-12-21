import json
import os

import numpy as np
import pytest

import surgkit
from surgkit.eval import benchmark as bm
from surgkit.frameworks.base import Perception

CONFIG = """
[benchmark]
name = "t"
output = "{out}"
episodes = {episodes}
base_seed = 100

[[env]]
id = "toy/Reach-v0"

[[env]]
id = "toy/PickLift-v0"
name = "pick"
max_steps = 30
kwargs = {{ image_size = 32 }}

[[policy]]
name = "expert"
framework = "oracle"

[[policy]]
name = "noise"
framework = "random"
kwargs = {{ seed = 1 }}

[[perturbation]]
name = "clean"

[[perturbation]]
name = "shaky"
wrappers = [ {{ type = "action_noise", sigma = 3.0 }} ]
"""


def write_config(tmp_path, episodes=4):
    path = tmp_path / "bench.toml"
    path.write_text(CONFIG.format(out=tmp_path / "out", episodes=episodes))
    return str(path)


def test_benchmark_runs_every_cell_and_summarises(tmp_path):
    config = bm.BenchmarkConfig.from_file(write_config(tmp_path))
    assert len(config.cells()) == 8
    lines = []
    out = bm.run_benchmark(config, log=lines.append)
    rows = bm.read_results(os.path.join(out, "results.jsonl"))
    assert len(rows) == 8 * 4
    assert {r["seed"] for r in rows} == {100, 101, 102, 103}
    table = {(r["env"], r["perturbation"], r["policy"]): r for r in bm.summarize_results(rows)}
    assert len(table) == 8
    assert table[("toy/Reach-v0", "clean", "expert")]["success_rate"] == 1.0
    assert table[("pick", "clean", "expert")]["success_rate"] == 1.0
    assert table[("toy/Reach-v0", "clean", "noise")]["success_rate"] == 0.0
    assert table[("pick", "clean", "noise")]["length_mean"] == 30  # per-env max_steps applied
    assert "metric.distance" in table[("pick", "clean", "expert")]
    assert sorted(os.listdir(out)) == ["benchmark.json", "results.jsonl", "summary.csv", "summary.md"]
    text = open(os.path.join(out, "summary.md")).read()
    assert "100.0% [51.0%, 100.0%]" in text and text.count("\n") == 2 + 8


def test_benchmark_resumes_and_extends(tmp_path):
    out = bm.run_benchmark(bm.BenchmarkConfig.from_file(write_config(tmp_path, 2)), log=lambda s: None)
    path = os.path.join(out, "results.jsonl")
    assert len(bm.read_results(path)) == 16
    lines = []
    bm.run_benchmark(bm.BenchmarkConfig.from_file(write_config(tmp_path, 2)), log=lines.append)
    assert len(bm.read_results(path)) == 16  # nothing rerun
    assert all(line.startswith("[skip]") for line in lines)
    bm.run_benchmark(bm.BenchmarkConfig.from_file(write_config(tmp_path, 3)), log=lambda s: None)
    rows = bm.read_results(path)
    assert len(rows) == 24  # only the new seed was run
    assert sum(1 for r in rows if r["seed"] == 102) == 8


def test_torn_last_line_is_ignored_and_rerun(tmp_path):
    out = bm.run_benchmark(bm.BenchmarkConfig.from_file(write_config(tmp_path, 2)), log=lambda s: None)
    path = os.path.join(out, "results.jsonl")
    lines = open(path).read().splitlines()
    with open(path, "w") as handle:
        handle.write("\n".join(lines[:-1]) + "\n" + lines[-1][:20])  # killed mid-write
    assert len(bm.read_results(path)) == 15
    bm.run_benchmark(bm.BenchmarkConfig.from_file(write_config(tmp_path, 2)), log=lambda s: None)
    assert len(bm.summarize_results(bm.read_results(path))) == 8
    assert all(r["episodes"] == 2 for r in bm.summarize_results(bm.read_results(path)))


def test_shards_partition_the_cells(tmp_path):
    config = bm.BenchmarkConfig.from_file(write_config(tmp_path, 1))
    bm.run_benchmark(config, shard=(0, 2), log=lambda s: None)
    path = os.path.join(config.output, "results.jsonl")
    assert len(bm.read_results(path)) == 4
    bm.run_benchmark(config, shard=(1, 2), log=lambda s: None)
    assert len({r["cell"] for r in bm.read_results(path)}) == 8
    with pytest.raises(ValueError):
        bm.run_benchmark(config, shard=(2, 2))
    assert bm.parse_shard("3/8") == (3, 8)
    with pytest.raises(ValueError):
        bm.parse_shard("3")


def test_a_broken_policy_does_not_stop_the_benchmark(tmp_path):
    path = tmp_path / "b.toml"
    path.write_text(
        '[benchmark]\noutput = "{}"\nepisodes = 2\n[[env]]\nid = "toy/Reach-v0"\n'
        '[[policy]]\nname = "missing"\nframework = "monai"\n'
        '[[policy]]\nname = "expert"\nframework = "oracle"\n'.format(tmp_path / "o")
    )
    lines = []
    out = bm.run_benchmark(bm.BenchmarkConfig.from_file(str(path)), log=lines.append)
    assert any(line.startswith("[fail]") and "missing" in line for line in lines)
    table = bm.summarize_results(bm.read_results(os.path.join(out, "results.jsonl")))
    assert [r["policy"] for r in table] == ["expert"]


class _Segmenter(Perception):
    def predict(self, image, **kwargs):
        return {"mask": np.zeros(image.shape[:2], dtype=np.uint8)}


def test_a_framework_that_is_not_a_policy_is_reported(tmp_path):
    entry = surgkit.FrameworkEntry(
        "test-segmenter", "Segmenter", "a perception model", "perception",
        "{}:_Segmenter".format(__name__),
    )
    surgkit.register_framework(entry, replace=True)
    path = tmp_path / "b.toml"
    path.write_text(
        '[benchmark]\noutput = "{}"\nepisodes = 2\n[[env]]\nid = "toy/Reach-v0"\n'
        '[[policy]]\nname = "seg"\nframework = "test-segmenter"\n'.format(tmp_path / "o")
    )
    lines = []
    out = bm.run_benchmark(bm.BenchmarkConfig.from_file(str(path)), log=lines.append)
    assert any("seg" in line and "is a perception, not a policy" in line for line in lines), lines
    assert bm.read_results(os.path.join(out, "results.jsonl")) == []


def test_config_validation():
    with pytest.raises(surgkit.SurgKitError, match="no \\[\\[env\\]\\]"):
        bm.BenchmarkConfig.from_dict({"policy": [{"name": "a", "framework": "zero"}]})
    with pytest.raises(surgkit.SurgKitError, match="no \\[\\[policy\\]\\]"):
        bm.BenchmarkConfig.from_dict({"env": [{"id": "toy/Reach-v0"}]})
    with pytest.raises(surgkit.SurgKitError, match="unique"):
        bm.BenchmarkConfig.from_dict(
            {
                "env": [{"id": "toy/Reach-v0"}],
                "policy": [{"name": "a", "framework": "zero"}, {"name": "a", "framework": "random"}],
            }
        )


def test_compare_policies_pairs_by_seed(tmp_path):
    config = bm.BenchmarkConfig.from_file(write_config(tmp_path, 12))
    out = bm.run_benchmark(config, log=lambda s: None)
    rows = bm.read_results(os.path.join(out, "results.jsonl"))
    comparison = {(r["env"], r["perturbation"]): r for r in bm.compare_policies(rows, "expert", "noise")}
    clean = comparison[("toy/Reach-v0", "clean")]
    assert clean["n"] == 12 and clean["rate_a"] == 1.0 and clean["rate_b"] == 0.0
    assert clean["a_only"] == 12 and clean["b_only"] == 0
    assert clean["p_value"] == pytest.approx(2 * 0.5 ** 12)
    assert clean["p_holm"] >= clean["p_value"]
    assert bm.compare_policies(rows, "expert", "nobody") == []


def test_last_record_wins_when_an_episode_was_rerun():
    base = {
        "cell": "c", "env": "e", "perturbation": "p", "policy": "x", "env_id": "e", "seed": 0,
        "success_ever": False, "episode_return": 0.0, "length": 1, "terminated": False, "truncated": True,
    }
    failed = dict(base, success=None, error="boom")
    passed = dict(base, success=True, error=None)
    table = bm.summarize_results([failed, passed])
    assert table[0]["episodes"] == 1 and table[0]["errors"] == 0 and table[0]["success_rate"] == 1.0
    assert bm.format_table([]) == "(no results)\n"
    json.dumps(table)


def test_summary_follows_the_config_order_not_arrival_order(tmp_path):
    config = bm.BenchmarkConfig.from_file(write_config(tmp_path, 2))
    # Shards finish in any order: run the last one first.
    for shard in (2, 0, 1):
        out = bm.run_benchmark(config, shard=(shard, 3), log=lambda s: None)
    grid = json.load(open(os.path.join(out, "benchmark.json")))
    assert grid["cells"] == [bm._key(e.label, p.name, x.name) for e, p, x in config.cells()]
    assert grid["benchmark"]["episodes"] == 2 and grid["surgkit_version"] == surgkit.__version__
    rows = bm.read_results(os.path.join(out, "results.jsonl"))
    def keys(table):
        return [bm._key(r["env"], r["policy"], r["perturbation"]) for r in table]

    arrival = keys(bm.summarize_results(rows))
    listed = keys(bm.write_summary(out))
    assert listed == grid["cells"] and arrival != grid["cells"]
