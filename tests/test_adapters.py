"""Adapter logic, tested against stand-ins for the frameworks.

These tests pin down what SurgKit sends to and expects from each framework
(key names, array shapes, call order).  They cannot prove that the real
framework agrees; the ``test_integration_*`` files do that for the backends
that can be installed on an ordinary machine.
"""

import io
import sys
import threading
import types

import numpy as np
import pytest

import surgkit
from surgkit.errors import SurgKitError
from surgkit.frameworks import biomni as biomni_adapter
from surgkit.frameworks import cosmos_h
from surgkit.types import ActionSpec, EnvSpec, make_obs

# -- GR00T-H -------------------------------------------------------------------

MODALITY = {
    "video": {"modality_keys": ["endoscope"], "delta_indices": [0]},
    "state": {"modality_keys": ["psm1_pose", "psm1_gripper"], "delta_indices": [0]},
    "action": {"modality_keys": ["psm1_pose", "psm1_gripper"], "delta_indices": list(range(16))},
    "language": {"modality_keys": ["annotation.human.task_description"], "delta_indices": [0]},
}


TAG = "hamlyn_dvrk_30hz"


class FakeGr00tPolicy:
    """Checks its input the way Gr00tPolicy(strict=True) does and returns a chunk."""

    instances = []

    def __init__(self, embodiment_tag, model_path, *, device, strict=True):
        self.args = (embodiment_tag, model_path, device, strict)
        self.observations = []
        self.resets = 0
        FakeGr00tPolicy.instances.append(self)

    def get_modality_config(self):
        return {k: types.SimpleNamespace(**v) for k, v in MODALITY.items()}

    def get_action(self, observation, options=None):
        video = observation["video"]["endoscope"]
        assert video.dtype == np.uint8 and video.ndim == 5 and video.shape[:2] == (1, 1) and video.shape[-1] == 3
        for key, dim in (("psm1_pose", 7), ("psm1_gripper", 1)):
            value = observation["state"][key]
            assert value.dtype == np.float32 and value.shape == (1, 1, dim), (key, value.shape)
        language = observation["language"]["annotation.human.task_description"]
        assert isinstance(language, list) and isinstance(language[0], list) and isinstance(language[0][0], str)
        self.observations.append(observation)
        pose = np.tile(observation["state"]["psm1_pose"][0], (16, 1))[None]  # (1, 16, 7)
        return {"psm1_pose": pose, "psm1_gripper": np.full((1, 16, 1), 0.5, np.float32)}, {}

    def reset(self, options=None):
        self.resets += 1
        return {}


@pytest.fixture
def fake_gr00t(monkeypatch):
    package = types.ModuleType("gr00t")
    policy = types.ModuleType("gr00t.policy")
    policy.Gr00tPolicy = FakeGr00tPolicy
    package.policy = policy
    monkeypatch.setitem(sys.modules, "gr00t", package)
    monkeypatch.setitem(sys.modules, "gr00t.policy", policy)
    FakeGr00tPolicy.instances.clear()
    return FakeGr00tPolicy


def test_groot_h_explains_a_gated_backbone(fake_gr00t, monkeypatch):
    # What transformers raises when the checkpoint's backbone repository needs a login.
    def refused(self, *args, **kwargs):
        raise OSError(
            "You are trying to access a gated repo.\nMake sure to have access to it at "
            "https://huggingface.co/nvidia/Cosmos-Reason2-2B.\n401 Client Error."
        )

    monkeypatch.setattr(fake_gr00t, "__init__", refused)
    with pytest.raises(surgkit.SurgKitError, match="accept its terms .* set HF_TOKEN.*Cosmos-Reason2-2B"):
        surgkit.load("groot-h", model_path="nvidia/GR00T-H-N1.7", embodiment_tag="hamlyn_dvrk_30hz")

    def broken(self, *args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(fake_gr00t, "__init__", broken)
    with pytest.raises(OSError, match="No space left"):
        surgkit.load("groot-h", model_path="/ckpt", embodiment_tag="x")


def dvrk_obs():
    return make_obs(
        images={"scene": np.full((48, 64, 3), 7, np.uint8)},
        state={"ee_pose": np.arange(7), "jaw": [0.3]},
        instruction="pick up the needle",
    )


def test_groot_h_builds_the_model_input_and_returns_a_chunk(fake_gr00t):
    policy = surgkit.load(
        "groot-h",
        model_path="/ckpt",
        embodiment_tag="new_embodiment",
        device="cuda:1",
        state={"psm1_pose": "ee_pose", "psm1_gripper": "jaw"},
    )
    backend = fake_gr00t.instances[0]
    assert backend.args == ("new_embodiment", "/ckpt", "cuda:1", True)
    assert policy.action_horizon == 16 and policy.action_keys == ["psm1_pose", "psm1_gripper"]
    chunk = policy.act(dvrk_obs())  # the single camera is matched automatically
    assert chunk.shape == (16, 8) and chunk.dtype == np.float32
    assert np.allclose(chunk[0], [0, 1, 2, 3, 4, 5, 6, 0.5])
    sent = backend.observations[0]
    assert sent["video"]["endoscope"].shape == (1, 1, 48, 64, 3)
    assert sent["language"]["annotation.human.task_description"] == [["pick up the needle"]]
    policy.reset()
    assert backend.resets == 1


def test_groot_h_state_sources_slices_zeros_and_instruction_override(fake_gr00t):
    policy = surgkit.load(
        "groot-h",
        embodiment_tag=TAG,
        state={"psm1_pose": ["packed", 1, 8], "psm1_gripper": {"zeros": 1}},
        cameras={"endoscope": "left"},
        instruction="retract the tissue",
        action_keys=["psm1_gripper"],
    )
    obs = make_obs(
        images={"left": np.zeros((8, 8, 3), np.uint8), "right": np.zeros((8, 8, 3), np.uint8)},
        state={"packed": np.arange(10)},
        instruction="ignored",
    )
    chunk = policy.act(obs)
    assert chunk.shape == (16, 1)
    sent = fake_gr00t.instances[0].observations[0]
    assert np.allclose(sent["state"]["psm1_pose"][0, 0], np.arange(1, 8))
    assert np.allclose(sent["state"]["psm1_gripper"], 0)
    assert sent["language"]["annotation.human.task_description"] == [["retract the tissue"]]


def test_groot_h_state_can_be_joined_from_several_sources(fake_gr00t):
    mapping = {"psm1_pose": {"concat": ["xyz", ["quat", 0, 4]]}, "psm1_gripper": "jaw"}
    policy = surgkit.load("groot-h", embodiment_tag=TAG, state=mapping)
    obs = make_obs(
        images={"scene": np.zeros((8, 8, 3), np.uint8)},
        state={"xyz": [1, 2, 3], "quat": [1, 0, 0, 0, 9], "jaw": [0.5]},
    )
    policy.act(obs)
    sent = fake_gr00t.instances[0].observations[0]
    assert np.allclose(sent["state"]["psm1_pose"][0, 0], [1, 2, 3, 1, 0, 0, 0])


def test_groot_h_needs_an_embodiment_and_names_the_checkpoints(fake_gr00t, tmp_path):
    with pytest.raises(surgkit.SurgKitError, match="pass embodiment_tag=.*statistics.json lists them"):
        surgkit.load("groot-h", model_path="nvidia/GR00T-H-N1.7")
    (tmp_path / "statistics.json").write_text('{"ucb_dvrk": {}, "hamlyn_dvrk_30hz": {}}')
    with pytest.raises(surgkit.SurgKitError, match="has: hamlyn_dvrk_30hz, ucb_dvrk"):
        surgkit.load("groot-h", model_path=str(tmp_path))
    assert fake_gr00t.instances == []


def test_groot_h_reports_when_each_action_of_a_chunk_applies(fake_gr00t):
    policy = surgkit.load("groot-h", embodiment_tag=TAG)
    assert policy.action_offsets == list(range(16)) and policy.action_horizon == 16


def test_groot_h_explains_mismatches(fake_gr00t):
    policy = surgkit.load("groot-h", embodiment_tag=TAG)
    with pytest.raises(SurgKitError, match="requires the state key 'psm1_pose'.*zeros"):
        policy.act(dvrk_obs())
    policy = surgkit.load("groot-h", embodiment_tag=TAG, state={"psm1_pose": "ee_pose", "psm1_gripper": "jaw"})
    two_cameras = make_obs(
        images={"a": np.zeros((8, 8, 3), np.uint8), "b": np.zeros((8, 8, 3), np.uint8)},
        state={"ee_pose": np.zeros(7), "jaw": [0]},
    )
    with pytest.raises(SurgKitError, match=r"expects cameras \['endoscope'\].*has \['a', 'b'\]"):
        policy.act(two_cameras)
    with pytest.raises(SurgKitError, match="no image 'nope'"):
        surgkit.load("groot-h", embodiment_tag=TAG, cameras={"endoscope": "nope"}, state={"psm1_pose": "ee_pose", "psm1_gripper": "jaw"}).act(dvrk_obs())
    # 8 model dimensions cannot drive a 5-dimensional simulator without a transform.
    policy.bind_spec(EnvSpec("surrol/NeedlePick-v0", "surrol", "NeedlePick-v0", ActionSpec.box(5, control="delta")))
    with pytest.raises(SurgKitError, match="8-dimensional.*takes 5.*action_transform"):
        policy.act(dvrk_obs())


def to_delta(actions, obs):
    """Absolute pose targets -> the simulator's 5-D delta command (test double)."""
    delta = actions["psm1_pose"][:, :3] - obs["state"]["ee_pose"][:3]
    return np.concatenate([delta, np.zeros((len(delta), 1)), actions["psm1_gripper"] - 0.5], axis=1)


def test_groot_h_action_transform_by_function_and_by_path(fake_gr00t):
    mapping = {"psm1_pose": "ee_pose", "psm1_gripper": "jaw"}
    for transform in (to_delta, "tests.test_adapters:to_delta" if "tests.test_adapters" in sys.modules else __name__ + ":to_delta"):
        policy = surgkit.load("groot-h", embodiment_tag=TAG, state=mapping, action_transform=transform)
        policy.bind_spec(EnvSpec("s/t", "s", "t", ActionSpec.box(5)))
        chunk = policy.act(dvrk_obs())
        assert chunk.shape == (16, 5) and np.allclose(chunk, 0)


class FakeGr00tServer(threading.Thread):
    """Speaks the wire protocol of gr00t/policy/server_client.py (ZeroMQ REP + msgpack)."""

    def __init__(self):
        super().__init__(daemon=True)
        import zmq

        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.port = self.socket.bind_to_random_port("tcp://127.0.0.1")
        self.policy = FakeGr00tPolicy("tag", "path", device="cpu")
        self.requests = []

    @staticmethod
    def encode(obj):
        if isinstance(obj, np.ndarray):
            buffer = io.BytesIO()
            np.save(buffer, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buffer.getvalue()}
        return obj

    @staticmethod
    def decode(obj):
        if isinstance(obj, dict) and "__ndarray_class__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        return obj

    def run(self):
        import msgpack

        while True:
            request = msgpack.unpackb(self.socket.recv(), object_hook=self.decode)
            self.requests.append(request)
            endpoint = request.get("endpoint", "get_action")
            try:
                if endpoint == "kill":
                    self.socket.send(msgpack.packb({"status": "ok"}))
                    return
                if endpoint == "get_modality_config":
                    # The real server wraps each ModalityConfig like this.
                    result = {k: {"__ModalityConfig_class__": True, "as_json": v} for k, v in MODALITY.items()}
                elif endpoint == "get_action":
                    result = self.policy.get_action(**request["data"])
                elif endpoint == "reset":
                    result = self.policy.reset(**request["data"])
                else:
                    raise ValueError("Unknown endpoint: {}".format(endpoint))
                self.socket.send(msgpack.packb(result, default=self.encode))
            except Exception as exc:
                self.socket.send(msgpack.packb({"error": str(exc)}))


def test_groot_h_through_its_inference_server_protocol():
    pytest.importorskip("zmq")
    pytest.importorskip("msgpack")
    server = FakeGr00tServer()
    server.start()
    policy = surgkit.load(
        "groot-h", host="127.0.0.1", port=server.port, state={"psm1_pose": "ee_pose", "psm1_gripper": "jaw"}
    )
    try:
        assert policy.video_keys == ["endoscope"] and policy.action_horizon == 16
        chunk = policy.act(dvrk_obs())
        assert chunk.shape == (16, 8) and np.allclose(chunk[3], [0, 1, 2, 3, 4, 5, 6, 0.5])
        policy.reset()
        assert [r["endpoint"] for r in server.requests] == ["get_modality_config", "get_action", "reset"]
        assert server.requests[1]["data"]["options"] is None
        assert server.policy.resets == 1
        with pytest.raises(SurgKitError, match="server error: Unknown endpoint"):
            policy._backend.call("explode", {})
    finally:
        policy._backend.call("kill", requires_input=False)
        policy.close()
        server.join(timeout=5)


def test_groot_h_server_timeout_is_reported():
    zmq = pytest.importorskip("zmq")
    pytest.importorskip("msgpack")
    context = zmq.Context()
    silent = context.socket(zmq.REP)  # accepts the request and never answers
    port = silent.bind_to_random_port("tcp://127.0.0.1")
    try:
        with pytest.raises(SurgKitError, match="did not answer within 300 ms"):
            surgkit.load("groot-h", host="127.0.0.1", port=port, timeout_ms=300)
    finally:
        silent.close(linger=0)
        context.term()


# -- Cosmos-H ------------------------------------------------------------------


def test_cosmos_prepare_actions_pads_and_validates():
    out = cosmos_h.prepare_actions(np.ones((24, 20)))
    assert out.shape == (24, 44) and out.dtype == np.float32
    assert np.all(out[:, :20] == 1) and np.all(out[:, 20:] == 0)
    with pytest.raises(ValueError, match="chunks of 12; got 10"):
        cosmos_h.prepare_actions(np.zeros((10, 20)))
    with pytest.raises(ValueError, match="at most 44"):
        cosmos_h.prepare_actions(np.zeros((12, 45)))
    with pytest.raises(ValueError, match=r"shape \(T, D\)"):
        cosmos_h.prepare_actions(np.zeros(12))
    encoder = cosmos_h.zscore_encoder(mean=np.full(20, 1.0), std=np.full(20, 2.0))
    assert np.allclose(cosmos_h.prepare_actions(np.full((12, 20), 5.0), encoder)[:, :20], 2.0)
    assert np.all(np.isfinite(cosmos_h.zscore_encoder([0.0], [0.0])(np.ones((1, 1)))))


def test_cosmos_resize_frame():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, 320:] = 200
    small = cosmos_h.resize_frame(frame)
    assert small.shape == (288, 512, 3) and small.dtype == np.uint8
    assert small[:, :250].max() == 0 and small[:, 262:].min() == 200
    same = np.zeros((288, 512, 3), np.uint8)
    assert cosmos_h.resize_frame(same).shape == same.shape
    gradient = np.tile(np.linspace(0, 255, 64).astype(np.uint8)[None, :, None], (36, 1, 3))
    up = cosmos_h.resize_frame(gradient)
    assert np.all(np.diff(up[0, :, 0].astype(int)) >= 0) and up.min() == 0 and up.max() == 255


class FakePipeline:
    instances = []

    def __init__(self, experiment, checkpoint, credentials, context_parallel_size):
        self.args = (experiment, checkpoint, credentials, context_parallel_size)
        self.calls = []
        self.cleaned = False
        FakePipeline.instances.append(self)

    def step_inference(self, img_array, action, guidance, seed, num_latent_conditional_frames):
        assert img_array.shape == (288, 512, 3) and img_array.dtype == np.uint8
        assert action.shape == (12, 44) and action.dtype == np.float32
        self.calls.append((int(img_array[0, 0, 0]), guidance, seed, num_latent_conditional_frames))
        start = int(img_array[0, 0, 0])
        video = np.stack([np.full((288, 512, 3), start + i, np.uint8) for i in range(13)])
        return video[-1], video

    def cleanup(self):
        self.cleaned = True


@pytest.fixture
def fake_cosmos(monkeypatch, tmp_path):
    (tmp_path / "cosmos_predict2").mkdir()
    names = [
        "cosmos_predict2",
        "cosmos_predict2._src",
        "cosmos_predict2._src.predict2",
        "cosmos_predict2._src.predict2.action",
        "cosmos_predict2._src.predict2.action.inference",
        "cosmos_predict2._src.predict2.action.inference.inference_pipeline",
    ]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[names[-1]].ActionVideo2WorldInference = FakePipeline
    torch = types.ModuleType("torch")
    torch.grad_enabled = True
    torch.set_grad_enabled = lambda flag: setattr(torch, "grad_enabled", flag)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    FakePipeline.instances.clear()
    return tmp_path, torch


def test_cosmos_h_rolls_out_autoregressively(fake_cosmos):
    repo, torch = fake_cosmos
    model = surgkit.load("cosmos-h", repo_dir=str(repo), checkpoint="w.safetensors")
    pipeline = FakePipeline.instances[0]
    assert pipeline.args[1] == "w.safetensors" and pipeline.args[0] == cosmos_h.DEFAULT_EXPERIMENT
    assert torch.grad_enabled is False
    assert (model.actions_per_call, model.frames_per_action) == (12, 1.0)
    context = np.full((2, 480, 640, 3), 10, np.uint8)  # only the last context frame is used
    frames = model.generate(context, np.zeros((24, 20)), seed=7)
    assert frames.shape == (24, 288, 512, 3) and frames.dtype == np.uint8
    # Each chunk drops its reconstructed context frame and starts from the previous chunk's last frame.
    assert [int(f[0, 0, 0]) for f in frames[[0, 11, 12, 23]]] == [11, 22, 23, 34]
    # guidance 0 (the upstream scripts' value, not the pipeline default of 3) and seed + chunk index
    assert pipeline.calls == [(10, 0.0, 7, 1), (22, 0.0, 8, 1)]
    assert model.generate(context[0], np.zeros((12, 44))).shape[0] == 12  # a single frame is accepted
    model.close()
    assert pipeline.cleaned


def test_cosmos_h_rejects_a_wrong_repo_dir(tmp_path):
    with pytest.raises(SurgKitError, match="not a Cosmos-H-Surgical-Simulator checkout"):
        cosmos_h.CosmosHSimulator(str(tmp_path))


# -- Biomni --------------------------------------------------------------------


class FakeA1:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.tools = []
        FakeA1.instances.append(self)

    def go(self, prompt):
        return ["step 1: plan", "step 2: execute"], "I looked.<solution> 42 </solution>"

    def add_tool(self, fn):
        self.tools.append(fn.__name__)


@pytest.fixture
def fake_biomni(monkeypatch):
    package = types.ModuleType("biomni")
    agent = types.ModuleType("biomni.agent")
    agent.A1 = FakeA1
    package.agent = agent
    monkeypatch.setitem(sys.modules, "biomni", package)
    monkeypatch.setitem(sys.modules, "biomni.agent", agent)
    FakeA1.instances.clear()
    return FakeA1


def test_biomni_agent_runs_and_skips_the_data_lake_by_default(fake_biomni):
    agent = surgkit.load("biomni", path="/tmp/b", llm="claude-sonnet-4-5", source="Anthropic", tools="surgkit")
    backend = fake_biomni.instances[0]
    assert backend.kwargs == {
        "path": "/tmp/b",
        "timeout_seconds": 600,
        "llm": "claude-sonnet-4-5",
        "source": "Anthropic",
        "expected_data_lake_files": [],
    }
    assert backend.tools == ["surgkit_list_tasks", "surgkit_evaluate"]
    result = agent.run("How many ports does a cholecystectomy use?")
    assert result.answer == "42" and result.log == ["step 1: plan", "step 2: execute"]
    assert "<solution>" in result.extras["final_message"]
    surgkit.load("biomni", download_data_lake=True)
    assert "expected_data_lake_files" not in fake_biomni.instances[1].kwargs


def test_biomni_answer_extraction():
    assert biomni_adapter.extract_answer("a <solution>x</solution> b <solution>\ny\n</solution>") == "y"
    assert biomni_adapter.extract_answer("  plain text ") == "plain text"
    assert biomni_adapter.extract_answer(["not", "a", "string"]) == "['not', 'a', 'string']"


def test_surgkit_tools_are_usable_by_an_agent():
    tasks = biomni_adapter.surgkit_list_tasks("toy")
    assert {t["id"] for t in tasks} == {"toy/Reach-v0", "toy/PickLift-v0"}
    summary = biomni_adapter.surgkit_evaluate("toy/Reach-v0", "oracle", episodes=3)
    assert summary["success_rate"] == 1.0 and summary["episodes"] == 3
    for tool in biomni_adapter.surgkit_tools():
        assert tool.__doc__ and "Args:" in tool.__doc__  # Biomni builds the tool schema from this


def test_unavailable_frameworks_fail_with_instructions():
    for name in ("cosmos-h", "biomni"):
        with pytest.raises(surgkit.BackendNotAvailable, match="frameworks." + name):
            surgkit.load(name)
