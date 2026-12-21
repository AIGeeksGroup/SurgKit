import json

import pytest

import surgkit
from surgkit import registry
from surgkit.cli import main
from surgkit.config import backend_location, load_config
from surgkit.simulators.base import SimulatorBackend, TaskInfo
from surgkit.simulators.toy import ToyEnv


def test_builtin_catalogue_matches_the_readme():
    simulators = {s["name"] for s in surgkit.list_simulators()}
    frameworks = {f["name"]: f["role"] for f in surgkit.list_frameworks()}
    assert {"surrol", "orbit-surgical", "sonogym", "i4h"} <= simulators
    assert frameworks["groot-h"] == "policy" and frameworks["cosmos-h"] == "world_model"
    assert frameworks["monai"] == "perception" and frameworks["biomni"] == "agent"


def test_task_catalogue_is_available_without_any_simulator():
    tasks = {t.id: t for t in surgkit.list_tasks()}
    assert "surrol/NeedlePick-v0" in tasks and tasks["surrol/NeedlePick-v0"].oracle
    assert "orbit-surgical/Isaac-Lift-Needle-PSM-IK-Rel-v0" in tasks
    assert "sonogym/Isaac-robot-US-guided-surgery-v0" in tasks
    assert "i4h/panda_phantom" in tasks
    assert len(surgkit.list_tasks("orbit-surgical")) == 54
    assert len(surgkit.list_tasks("surrol")) == 10
    assert len({t.id for t in surgkit.list_tasks()}) == len(surgkit.list_tasks())
    with pytest.raises(surgkit.UnknownIdError):
        surgkit.list_tasks("nope")


@pytest.mark.parametrize("bad", ["NeedlePick-v0", "/x", "toy/", "nope/Task"])
def test_bad_ids_are_explained(bad):
    with pytest.raises(surgkit.UnknownIdError):
        surgkit.make(bad)


def test_unknown_names_list_the_known_ones():
    with pytest.raises(surgkit.UnknownIdError, match="known frameworks: .*groot-h"):
        surgkit.load("gr00t")
    with pytest.raises(surgkit.UnknownIdError, match="toy simulator has no task"):
        surgkit.make("toy/Suture-v0")


def test_missing_backend_says_how_to_get_it():
    with pytest.raises(surgkit.BackendNotAvailable) as excinfo:
        surgkit.make("sonogym/Isaac-robot-US-guidance-v0")
    message = str(excinfo.value)
    assert "cannot import" in message and "Install:" in message
    assert "[simulators.sonogym]" in message


def test_where_argument_is_validated():
    with pytest.raises(ValueError):
        surgkit.make("toy/Reach-v0", where="cloud")
    with pytest.raises(ValueError):
        surgkit.make("toy/Reach-v0", python="p", address="a:1")
    with pytest.raises(ValueError):
        surgkit.make("toy/Reach-v0", where="local", python="p")


def test_third_party_simulator_registration():
    class Mine(SimulatorBackend):
        name = "mine"

        def tasks(self):
            return [TaskInfo("Reach-v0", "arm", "reach")]

        def make(self, task, **kwargs):
            return ToyEnv(task, **kwargs)

    module = type(pytest)("mine_backend")
    module.Mine = Mine
    import sys

    sys.modules["mine_backend"] = module
    try:
        entry = surgkit.SimulatorEntry("mine", "Mine", "a lab's simulator", "mine_backend:Mine")
        surgkit.register_simulator(entry)
        with pytest.raises(ValueError, match="already registered"):
            surgkit.register_simulator(entry)
        assert [t.id for t in surgkit.list_tasks("mine")] == ["mine/Reach-v0"]
        env = surgkit.make("mine/Reach-v0")
        assert env.reset(seed=0)[0]["instruction"]
        with pytest.raises(ValueError):
            surgkit.register_simulator(surgkit.SimulatorEntry("a/b", "x", "y", "m:c"))
        with pytest.raises(ValueError, match="role"):
            surgkit.register_framework(surgkit.FrameworkEntry("f", "F", "s", "planner", "m:c"))
    finally:
        registry._SIMULATORS.pop("mine", None)
        registry._clear_backend_cache("mine")
        del sys.modules["mine_backend"]


def test_requires_alternatives():
    assert registry.missing_imports(("json", "nope_a|os")) == []
    assert registry.missing_imports(("nope_a|nope_b", "nope.child")) == ["nope_a|nope_b", "nope.child"]


def test_config_file_and_environment_overrides(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text(
        '[simulators.sonogym]\npython = "~/envs/sg/bin/python"\ncwd = "/data/SonoGym"\n'
        'startup_timeout = 1200\nenv = { OMNI_KIT_ACCEPT_EULA = "YES", N = 3 }\n'
        '[frameworks.groot-h]\naddress = "gpu-node:5555"\n'
    )
    monkeypatch.setenv("SURGKIT_CONFIG", str(path))
    assert set(load_config()) == {"simulators", "frameworks"}
    location = backend_location("simulators", "sonogym")
    assert location.python.endswith("/envs/sg/bin/python") and "~" not in location.python
    assert location.env == {"OMNI_KIT_ACCEPT_EULA": "YES", "N": "3"}
    assert location.cwd == "/data/SonoGym" and location.startup_timeout == 1200 and location.is_remote
    assert backend_location("frameworks", "groot-h").address == "gpu-node:5555"
    assert not backend_location("simulators", "surrol").is_remote
    monkeypatch.setenv("SURGKIT_GROOT_H_ADDRESS", "other:1")
    assert backend_location("frameworks", "groot-h").address == "other:1"
    monkeypatch.setenv("SURGKIT_ORBIT_SURGICAL_PYTHON", "/x/python")
    assert backend_location("simulators", "orbit-surgical").python == "/x/python"
    statuses = {s["name"]: s for s in surgkit.list_simulators()}
    assert statuses["sonogym"]["available"] and "worker" in statuses["sonogym"]["status"]


# -- command line -------------------------------------------------------------


def test_cli_list_and_doctor(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "surrol" in out and "not installed" in out and "toy" in out
    assert main(["list", "tasks", "--simulator", "surrol"]) == 0
    out = capsys.readouterr().out
    assert out.count("surrol/") == 10 and "orbit-surgical/" not in out
    assert main(["list", "frameworks"]) == 0
    assert "world_model" in capsys.readouterr().out
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "ok  toy" in out and "--  sonogym" in out and "[simulators.sonogym]" in out
    assert "not reachable" in out


def test_cli_version_and_no_command(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == surgkit.__version__
    assert main([]) == 2


def test_cli_info_prints_the_spec(capsys):
    assert main(["info", "toy/Reach-v0", "--env-kwargs", '{"image_size": 32}']) == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["images"]["scene"]["shape"] == [32, 32, 3] and spec["action"]["dim"] == 4


def test_cli_run_reports_and_saves(capsys, tmp_path):
    out_file = tmp_path / "r.jsonl"
    code = main(
        ["run", "toy/PickLift-v0", "--policy", "oracle", "--episodes", "3", "--seed", "5",
         "--record", str(tmp_path / "rec"), "--out", str(out_file)]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "success: 100.0% (3/3), 95% CI [43.9%, 100.0%]" in out
    assert out.count("seed ") == 3 and "distance:" in out
    assert [json.loads(line)["seed"] for line in out_file.read_text().splitlines()] == [5, 6, 7]
    assert len(list((tmp_path / "rec").iterdir())) == 2
    assert main(["run", "toy/Reach-v0", "--policy", "random", "--episodes", "2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["episodes"] == 2


def test_cli_errors_are_one_line_not_a_traceback(capsys):
    assert main(["run", "sonogym/Isaac-robot-US-guidance-v0"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: SonoGym is not available here") and "Traceback" not in err
    with pytest.raises(SystemExit):
        main(["run", "toy/Reach-v0", "--env-kwargs", "[1]"])


def test_cli_bench_and_summary(capsys, tmp_path):
    config = tmp_path / "b.toml"
    config.write_text(
        '[benchmark]\noutput = "{}"\nepisodes = 6\n[[env]]\nid = "toy/Reach-v0"\n'
        '[[policy]]\nname = "expert"\nframework = "oracle"\n'
        '[[policy]]\nname = "rand"\nframework = "random"\n'.format(tmp_path / "o")
    )
    assert main(["bench", str(config)]) == 0
    assert "| toy/Reach-v0 | clean | expert | 6 | 0 | 100.0%" in capsys.readouterr().out
    assert main(["summary", str(tmp_path / "o"), "--compare", "expert", "rand"]) == 0
    out = capsys.readouterr().out
    assert "exact McNemar" in out and "0.0312" in out  # 2 * 0.5**6
    assert main(["summary", str(tmp_path / "o"), "--compare", "expert", "ghost"]) == 0
    assert "no paired episodes" in capsys.readouterr().out
