"""The bridge between processes, exercised with real sockets and real subprocesses."""

import os
import threading
import time

import numpy as np
import pytest

import surgkit
from surgkit.errors import RemoteError, SurgKitError
from surgkit.frameworks.base import Agent, AgentResult, Perception, WorldModel
from surgkit.frameworks.baselines import RandomPolicy
from surgkit.remote import (
    Connection,
    RemoteEnv,
    RemotePolicy,
    Server,
    env_handlers,
    framework_handlers,
)
from surgkit.remote.client import RemoteAgent, RemotePerception, RemoteWorldModel


def serve_in_thread(handlers, description, **kwargs):
    server = Server(handlers, description=description, **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


@pytest.fixture
def toy_server():
    env = surgkit.make("toy/Reach-v0")
    server, thread = serve_in_thread(env_handlers(env), {"kind": "simulator", "name": "toy/Reach-v0"})
    yield server
    server.stop()
    thread.join(timeout=5)


def test_remote_env_matches_local_env(toy_server):
    local = surgkit.make("toy/Reach-v0")
    remote = RemoteEnv(Connection(toy_server.address))
    assert remote.spec == local.spec
    lo, _ = local.reset(seed=7)
    ro, _ = remote.reset(seed=7)
    surgkit.check_obs(ro, remote.spec)
    assert np.array_equal(lo["images"]["scene"], ro["images"]["scene"])
    for _ in range(5):
        action = local.oracle_action()
        assert np.allclose(action, remote.oracle_action())
        l = local.step(action)
        r = remote.step(action)
        assert np.allclose(l[0]["state"]["tip_position"], r[0]["state"]["tip_position"])
        assert l[1:4] == r[1:4]
        assert l[4]["success"] == r[4]["success"]
    assert np.array_equal(local.render(), remote.render())
    remote.close()
    remote.close()  # idempotent


def test_errors_cross_the_bridge_with_their_traceback(toy_server):
    remote = RemoteEnv(Connection(toy_server.address))
    remote.reset(seed=0)
    with pytest.raises(RemoteError) as excinfo:
        remote.step(np.zeros(9))  # wrong action size
    assert excinfo.value.error_type == "ValueError"
    assert "expected an action of shape (4,)" in str(excinfo.value)
    assert "worker traceback" in str(excinfo.value)
    # The server survives a failing call.
    obs, reward, terminated, truncated, info = remote.step(np.zeros(4))
    assert isinstance(reward, float)
    with pytest.raises(RemoteError, match="no method"):
        remote._connection.call("delete_everything")
    remote.close()


def test_several_clients_share_one_server(toy_server):
    a = Connection(toy_server.address)
    b = Connection(toy_server.address)
    assert a.call("spec")["id"] == b.call("spec")["id"] == "toy/Reach-v0"
    a.close()
    assert b.call("spec")["id"] == "toy/Reach-v0"
    b.close()


def test_token_is_required_when_set():
    env = surgkit.make("toy/Reach-v0")
    server, thread = serve_in_thread(
        env_handlers(env), {"kind": "simulator", "name": "toy/Reach-v0"}, token="secret"
    )
    try:
        with pytest.raises(RemoteError, match="token"):
            Connection(server.address)
        with pytest.raises(RemoteError, match="token"):
            Connection(server.address, token="wrong")
        ok = Connection(server.address, token="secret")
        assert ok.call("spec")["simulator"] == "toy"
        ok.close()
    finally:
        server.stop()
        thread.join(timeout=5)


def test_connecting_to_nothing_gives_a_clear_error():
    with pytest.raises(SurgKitError, match="cannot connect"):
        Connection(("127.0.0.1", 1), connect_timeout=2)


def test_proxy_refuses_a_server_of_the_wrong_kind(toy_server):
    with pytest.raises(SurgKitError, match="not a policy"):
        RemotePolicy(Connection(toy_server.address))


def test_remote_policy_round_trip():
    policy = RandomPolicy(seed=3)
    server, thread = serve_in_thread(
        framework_handlers(policy), {"kind": "framework", "role": "policy", "name": "random"}
    )
    try:
        env = surgkit.make("toy/Reach-v0")
        remote = RemotePolicy(Connection(server.address))
        report = surgkit.evaluate(env, remote, episodes=3)
        reference = surgkit.evaluate(env, RandomPolicy(seed=3), episodes=3)
        assert [e.episode_return for e in report.episodes] == [e.episode_return for e in reference.episodes]
        remote.close()
    finally:
        server.stop()
        thread.join(timeout=5)


def test_remote_policy_mirrors_the_chunk_properties():
    policy = RandomPolicy(seed=3)
    policy.action_offsets = [1, 2, 4]
    policy.action_horizon = 3
    server, thread = serve_in_thread(
        framework_handlers(policy), {"kind": "framework", "role": "policy", "name": "random"}
    )
    try:
        remote = RemotePolicy(Connection(server.address))
        assert remote.action_offsets == [1, 2, 4] and remote.action_horizon == 3
        assert not hasattr(remote, "action_keys")  # only what the policy has
        remote.close()
    finally:
        server.stop()
        thread.join(timeout=5)


class _Shift(WorldModel):
    frames_per_action = 1.0
    actions_per_call = 4

    def generate(self, frames, actions, *, prompt=None, seed=None):
        return np.stack([np.full_like(frames[-1], (seed or 0) + i) for i in range(len(actions))])


class _Threshold(Perception):
    def predict(self, image, threshold=100):
        return {"mask": (image[..., 0] > threshold).astype(np.uint8)}


class _Echo(Agent):
    def run(self, task, **kwargs):
        return AgentResult(answer=task.upper(), log=["thought"], extras={"n": kwargs.get("n", 0)})


@pytest.mark.parametrize(
    "framework, proxy_class, role",
    [(_Shift(), RemoteWorldModel, "world_model"), (_Threshold(), RemotePerception, "perception"), (_Echo(), RemoteAgent, "agent")],
)
def test_every_role_has_a_working_proxy(framework, proxy_class, role):
    server, thread = serve_in_thread(
        framework_handlers(framework), {"kind": "framework", "role": role, "name": "fake"}
    )
    try:
        proxy = proxy_class(Connection(server.address))
        if role == "world_model":
            assert proxy.actions_per_call == 4
            out = proxy.generate(np.zeros((1, 8, 8, 3), np.uint8), np.zeros((4, 2)), seed=5)
            assert out.shape == (4, 8, 8, 3) and out[2].max() == 7
        elif role == "perception":
            image = np.zeros((6, 6, 3), np.uint8)
            image[:3] = 200
            assert proxy.predict(image, threshold=150)["mask"].sum() == 18
        else:
            result = proxy.run("plan", n=2)
            assert (result.answer, result.log, result.extras) == ("PLAN", ["thought"], {"n": 2})
        proxy.close()
    finally:
        server.stop()
        thread.join(timeout=5)


# -- real subprocess workers ---------------------------------------------------


def test_make_in_a_worker_process(python_exe):
    env = surgkit.make("toy/PickLift-v0", python=python_exe, max_episode_steps=40)
    try:
        assert isinstance(env, RemoteEnv)
        assert env.spec.max_episode_steps == 40  # keyword arguments reached the worker
        report = surgkit.evaluate(env, surgkit.load("oracle"), episodes=3)
        assert report.summary()["success_rate"] == 1.0
        process = env._process
        assert process.running
    finally:
        env.close()
    assert not process.running
    assert process.popen.returncode == 0


def test_load_a_policy_in_a_worker_process(python_exe, toy_env):
    policy = surgkit.load("random", python=python_exe, seed=11)
    try:
        assert isinstance(policy, RemotePolicy)
        remote = surgkit.evaluate(toy_env, policy, episodes=2)
    finally:
        policy.close()
    local = surgkit.evaluate(toy_env, surgkit.load("random", seed=11), episodes=2)
    assert [e.episode_return for e in remote.episodes] == [e.episode_return for e in local.episodes]


def test_worker_start_failure_reports_the_cause(python_exe):
    with pytest.raises(SurgKitError) as excinfo:
        surgkit.make("toy/NoSuchTask-v0", python=python_exe)
    assert "failed to start" in str(excinfo.value)
    assert "NoSuchTask-v0" in str(excinfo.value)


def test_missing_interpreter_reports_the_cause():
    with pytest.raises(SurgKitError, match="cannot start a worker"):
        surgkit.make("toy/Reach-v0", python="/no/such/python")


def test_worker_exits_when_its_client_disappears(python_exe):
    env = surgkit.make("toy/Reach-v0", python=python_exe)
    process = env._process
    env._connection.close()  # simulate the parent crashing: no close(), no shutdown
    deadline = time.time() + 15
    while process.running and time.time() < deadline:
        time.sleep(0.1)
    assert not process.running
    env._closed = True


def test_non_json_kwargs_are_refused_before_starting_a_worker(python_exe):
    with pytest.raises(SurgKitError, match="JSON"):
        surgkit.make("toy/Reach-v0", python=python_exe, image_size=np.zeros(2))


def test_config_file_routes_a_backend_to_a_worker(tmp_path, monkeypatch, python_exe):
    # An interpreter in another directory stands for "another environment".
    wrapper = tmp_path / "python-wrapper"
    wrapper.write_text("#!/bin/sh\nexec {} \"$@\"\n".format(python_exe))
    wrapper.chmod(0o755)
    config = tmp_path / "config.toml"
    config.write_text('[simulators.toy]\npython = "{}"\nenv = {{ SURGKIT_PROBE = "1" }}\n'.format(wrapper))
    monkeypatch.setenv("SURGKIT_CONFIG", str(config))
    env = surgkit.make("toy/Reach-v0")
    try:
        assert isinstance(env, RemoteEnv)
        statuses = {s["name"]: s["status"] for s in surgkit.list_simulators()}
        assert statuses["toy"].startswith("remote (worker")
    finally:
        env.close()
    assert not isinstance(surgkit.make("toy/Reach-v0", where="local"), RemoteEnv)


def test_virtual_environments_sharing_a_base_python_are_different(tmp_path, python_exe):
    from surgkit.remote.launcher import same_interpreter

    other = tmp_path / "other-venv" / "bin"
    other.mkdir(parents=True)
    os.symlink(os.path.realpath(python_exe), other / "python")  # as `python -m venv` does
    assert not same_interpreter(str(other / "python"))
    assert same_interpreter(python_exe)
    assert same_interpreter(os.path.join(os.path.dirname(python_exe), "python3"))


def test_same_interpreter_in_config_runs_locally(tmp_path, monkeypatch, python_exe):
    config = tmp_path / "config.toml"
    config.write_text('[simulators.toy]\npython = "{}"\n'.format(python_exe))
    monkeypatch.setenv("SURGKIT_CONFIG", str(config))
    assert not isinstance(surgkit.make("toy/Reach-v0"), RemoteEnv)


def test_address_routes_to_a_running_server(toy_server, monkeypatch):
    host, port = toy_server.address
    env = surgkit.make("toy/Reach-v0", address="{}:{}".format(host, port))
    assert isinstance(env, RemoteEnv)
    env.close()
    monkeypatch.setenv("SURGKIT_TOY_ADDRESS", "tcp://{}:{}".format(host, port))
    env = surgkit.make("toy/Reach-v0")
    assert isinstance(env, RemoteEnv)
    with pytest.raises(SurgKitError, match="already"):
        surgkit.make("toy/Reach-v0", image_size=32)
    env.close()
