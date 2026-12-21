"""The adapters for NV-Segment, NV-Reason, Cosmos-Tokenizer-Surg and pi, against stand-ins.

The stand-ins behave like the real thing at the boundary the adapter touches
(checked against the real models; see the integration tests), so these tests
pin down what SurgKit sends and how it reads the answer.
"""

import contextlib
import json
import os
import stat
import sys
import textwrap
import threading
import types

import numpy as np
import pytest

import surgkit
from surgkit.cli import main
from surgkit.errors import SurgKitError
from surgkit.frameworks import _volumes, cosmos_tokenizer, nv_reason, pi
from surgkit.frameworks.base import Answer, Reasoner
from surgkit.remote import Connection, Server, framework_handlers
from surgkit.remote.client import RemoteReasoner

# -- a stand-in torch ------------------------------------------------------------


class _Array:
    """What the adapters need of a tensor: detach().cpu().numpy() and an affine."""

    def __init__(self, array, affine=None):
        self._array = np.asarray(array)
        if affine is not None:
            self.affine = _Array(affine)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._array


@pytest.fixture
def fake_torch(monkeypatch):
    torch = types.ModuleType("torch")
    torch.device = lambda name: "device:{}".format(name)
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    torch.no_grad = contextlib.nullcontext
    torch.inference_mode = contextlib.nullcontext
    torch.bfloat16 = "bfloat16"
    torch.float16 = "float16"
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


# -- NV-Segment --------------------------------------------------------------------

PIPELINE = '''
import numpy as np

CALLS = []
FAIL = None


class _Tensor:
    def __init__(self, array):
        self._array = array
        self.affine = None

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _Pipeline:
    def __init__(self, weights, device, options):
        self.weights, self.device, self.options = weights, device, options

    def transform_points(self, point, affine):
        return ("tensor-like", type(point).__name__, type(affine).__name__)

    def __call__(self, requests, **kwargs):
        CALLS.append((requests, kwargs))
        request = requests[0]
        volume = np.zeros((1, 4, 5, 6), np.float32)
        for index, label in enumerate(request.get("label_prompt", [])):
            volume[0, index + 1] = label
        if "points" in request:
            volume[:] = 255          # "not evaluated" everywhere ...
            volume[0, 1, 1, 1] = 1   # ... except the object under the click
        return [[{"pred": _Tensor(volume)}]]


class HuggingFacePipelineHelper:
    def __init__(self, name):
        assert name == "vista3d"

    def init_pipeline(self, weights, device=None, **options):
        if FAIL:
            raise AttributeError(FAIL)
        return _Pipeline(weights, device, options)
'''


def _checkpoint(directory):
    directory.mkdir()
    (directory / "hugging_face_pipeline.py").write_text(PIPELINE)
    (directory / "vista3d_pretrained_model").mkdir()
    labels = {"0": "background", "1": "liver", "3": "spleen", "17": "portal vein and splenic vein"}
    (directory / "metadata.json").write_text(
        json.dumps({"network_data_format": {"outputs": {"pred": {"channel_def": labels}}}})
    )
    return directory


@pytest.fixture
def segment_checkpoint(tmp_path, fake_torch):
    path = _checkpoint(tmp_path / "NV-Segment-CT")
    before = list(sys.path)
    yield path
    sys.path[:] = before
    sys.modules.pop("hugging_face_pipeline", None)


@pytest.fixture
def scan(tmp_path):
    path = tmp_path / "scan.nii.gz"
    path.write_bytes(b"not read by the stand-in")
    return str(path)


def _segmenter(checkpoint, **kwargs):
    from surgkit.frameworks.nv_segment import NVSegment

    return NVSegment(str(checkpoint), **kwargs)


def test_nv_segment_turns_class_names_into_prompts_and_returns_a_label_map(segment_checkpoint, scan):
    seg = _segmenter(segment_checkpoint, device="cpu", overlap=0.5)
    assert seg.label_names == {1: "liver", 3: "spleen", 17: "portal vein and splenic vein"}
    assert seg._pipeline.device == "device:cpu" and seg._pipeline.options == {"overlap": 0.5}
    out = seg.predict(scan, labels=["Spleen", 1, "17"])
    assert out["mask"].shape == (4, 5, 6) and out["mask"].dtype == np.uint8
    assert set(np.unique(out["mask"])) == {0, 1, 3, 17}
    calls = sys.modules["hugging_face_pipeline"].CALLS
    assert calls[-1] == ([{"image": scan, "label_prompt": [3, 1, 17]}], {"save_output": False})
    seg.close()
    seg.close()


def test_nv_segment_unknown_class_suggests_the_near_ones(segment_checkpoint, scan):
    seg = _segmenter(segment_checkpoint)
    with pytest.raises(SurgKitError, match="did you mean: portal vein and splenic vein"):
        seg.predict(scan, labels=["splen"])
    with pytest.raises(SurgKitError, match="see label_names"):
        seg.predict(scan, labels=["femur"])


def test_nv_segment_clicks_default_to_foreground_and_unevaluated_voxels_are_background(
    segment_checkpoint, scan
):
    seg = _segmenter(segment_checkpoint)
    out = seg.predict(scan, points=[[1, 1, 1], [2, 2, 2]])
    request = sys.modules["hugging_face_pipeline"].CALLS[-1][0][0]
    assert request["points"] == [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]] and request["point_labels"] == [1, 1]
    assert out["mask"].sum() == 1 and out["mask"][1, 1, 1] == 1


def test_nv_segment_passes_arrays_to_the_checkpoints_click_transform(segment_checkpoint):
    seg = _segmenter(segment_checkpoint)
    # The checkpoint's own code hands this function a tensor and a tensor-valued
    # affine; with current PyTorch that breaks, so the adapter converts both.
    result = seg._pipeline.transform_points(_Array(np.zeros((1, 1, 3))).numpy(), np.eye(4))
    assert list(result) == ["tensor-like", "ndarray", "ndarray"]


def test_nv_segment_checks_modality_arguments_and_files(segment_checkpoint, scan, tmp_path):
    seg = _segmenter(segment_checkpoint)
    seg.predict(scan, modality="MRI_BODY")
    assert sys.modules["hugging_face_pipeline"].CALLS[-1][0][0] == {"image": scan, "modality": "MRI_BODY"}
    with pytest.raises(ValueError, match="modality must be one of"):
        seg.predict(scan, modality="XRAY")
    with pytest.raises(TypeError, match="unexpected arguments: label"):
        seg.predict(scan, label=[3])
    with pytest.raises(SurgKitError, match="no such volume file"):
        seg.predict(str(tmp_path / "absent.nii.gz"))
    with pytest.raises(SurgKitError, match="carries no voxel size"):
        seg.predict(np.zeros((4, 5, 6), np.float32))


def test_nv_segment_writes_an_array_to_a_temporary_file_and_can_save_the_mask(
    segment_checkpoint, tmp_path
):
    nibabel = pytest.importorskip("nibabel")
    seg = _segmenter(segment_checkpoint)
    target = tmp_path / "out" / "mask.nii.gz"
    seg.predict(np.zeros((4, 5, 6), np.float32), labels=[3], spacing=(0.8, 0.8, 2.5), save_to=str(target))
    request = sys.modules["hugging_face_pipeline"].CALLS[-1][0][0]
    assert request["image"].endswith(".nii.gz") and not os.path.exists(request["image"])  # cleaned up
    saved = nibabel.load(str(target))
    assert saved.shape == (4, 5, 6) and set(np.unique(saved.get_fdata())) == {0.0, 3.0}
    scratch = seg._scratch
    seg.close()
    assert not os.path.exists(scratch)


def test_volume_file_keeps_the_spacing_of_an_array(tmp_path):
    nibabel = pytest.importorskip("nibabel")
    path, written = _volumes.volume_file(
        np.arange(24, dtype=np.int32).reshape(2, 3, 4), (0.5, 0.75, 3.0), str(tmp_path)
    )
    assert written
    loaded = nibabel.load(path)
    assert np.allclose(loaded.header.get_zooms()[:3], (0.5, 0.75, 3.0))
    assert np.array_equal(loaded.get_fdata(), np.arange(24).reshape(2, 3, 4))
    with pytest.raises(ValueError, match="array \\(X, Y, Z\\)"):
        _volumes.volume_file(np.zeros((2, 2)), (1, 1, 1), str(tmp_path))


def test_nv_segment_rejects_what_is_not_a_checkpoint_and_explains_transformers_5(
    segment_checkpoint, tmp_path
):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SurgKitError, match="not an NV-Segment checkpoint"):
        _segmenter(tmp_path / "empty")
    _segmenter(segment_checkpoint)
    sys.modules["hugging_face_pipeline"].FAIL = "'VISTA3DModel' object has no attribute 'all_tied_weights_keys'"
    with pytest.raises(SurgKitError, match="transformers<5"):
        _segmenter(segment_checkpoint)


def test_two_nv_segment_checkpoints_cannot_share_a_process(segment_checkpoint, tmp_path):
    _segmenter(segment_checkpoint)
    other = _checkpoint(tmp_path / "NV-Segment-CTMR")
    with pytest.raises(SurgKitError, match="process of its own"):
        _segmenter(other)


# -- NV-Reason ---------------------------------------------------------------------


def test_split_reasoning_separates_thinking_answer_and_tag():
    parts = nv_reason.split_reasoning("I will check the spleen.\n</think>\n\nNo.")
    assert parts == {"text": "No.", "reasoning": "I will check the spleen.", "tagged": ""}
    parts = nv_reason.split_reasoning("<think>a</think>FINDINGS: x\n<answer> Calcification </answer>")
    assert parts["reasoning"] == "a" and parts["tagged"] == "Calcification"
    assert parts["text"].startswith("FINDINGS: x")
    assert nv_reason.split_reasoning("plain")["text"] == "plain"


class _Inputs(dict):
    def to(self, device):
        self["_device"] = device
        return self

    @property
    def input_ids(self):
        return self["input_ids"]

    def keys(self):
        return [k for k in super().keys() if not k.startswith("_")]


class _FakeProcessor:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(("template", messages, kwargs))
        return "PROMPT"

    def __call__(self, **kwargs):
        self.calls.append(("process", kwargs))
        return _Inputs(input_ids=np.zeros((1, 5), np.int64))

    def batch_decode(self, tokens, **kwargs):
        return [self.reply] * len(tokens)

    reply = "Thinking it over.\n</think>\n\nNo."


class _FakeModel:
    def __init__(self):
        self.generated = []

    def eval(self):
        return self

    def to(self, device):
        self.device = device
        return self

    def generate(self, **kwargs):
        self.generated.append(kwargs)
        return np.zeros((1, 5 + min(7, kwargs["max_new_tokens"])), np.int64)


@pytest.fixture
def fake_transformers(monkeypatch, fake_torch):
    loaded = {}

    class AutoModelForImageTextToText:
        @staticmethod
        def from_pretrained(source, **kwargs):
            loaded["model"] = (source, kwargs)
            loaded["instance"] = _FakeModel()
            return loaded["instance"]

    class AutoProcessor:
        @staticmethod
        def from_pretrained(source, **kwargs):
            loaded["processor"] = (source, kwargs)
            loaded["processor_instance"] = _FakeProcessor()
            return loaded["processor_instance"]

    module = types.ModuleType("transformers")
    module.AutoModelForImageTextToText = AutoModelForImageTextToText
    module.AutoProcessor = AutoProcessor
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setenv("SURGKIT_MODELS", "/nonexistent-models-root")
    return loaded


def test_nv_reason_ct_follows_the_model_card(fake_transformers, scan):
    vlm = nv_reason.NVReason("nvidia/NV-Reason-CT", device="cpu", max_new_tokens=100)
    assert vlm.kind == "ct"
    assert fake_transformers["model"] == (
        "nvidia/NV-Reason-CT",
        {"dtype": "bfloat16", "attn_implementation": "sdpa", "trust_remote_code": True},
    )
    assert fake_transformers["processor"] == ("nvidia/NV-Reason-CT", {"trust_remote_code": True})
    answer = vlm.ask(scan, "Is the spleen enlarged?", region="abdomen")
    processor = fake_transformers["processor_instance"]
    template, process = processor.calls
    assert template[1] == [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Is the spleen enlarged?"}]}
    ]
    assert template[2] == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True}
    assert process[1] == {
        "text": "PROMPT", "images3d": [scan], "anatomy_region": "abdomen", "return_tensors": "pt"
    }
    generated = fake_transformers["instance"].generated[0]
    assert generated["max_new_tokens"] == 100 and generated["do_sample"] is False
    assert (answer.text, answer.reasoning) == ("No.", "Thinking it over.")
    assert answer.extras == {"new_tokens": 7, "truncated": False}
    assert vlm.ask(scan, "x", thinking=False, max_new_tokens=3).extras["truncated"] is True
    assert processor.calls[2][2]["enable_thinking"] is False
    vlm.close()
    vlm.close()


def test_nv_reason_uses_a_local_copy_when_there_is_one(fake_transformers, tmp_path, monkeypatch):
    monkeypatch.setenv("SURGKIT_MODELS", str(tmp_path))
    (tmp_path / "NV-Reason-CT").mkdir()
    (tmp_path / "NV-Reason-CT" / "config.json").write_text("{}")
    nv_reason.NVReason("nvidia/NV-Reason-CT")
    assert fake_transformers["model"][0] == str(tmp_path / "NV-Reason-CT")


def test_nv_reason_refuses_bad_arguments(fake_transformers, scan):
    with pytest.raises(SurgKitError, match="trust_remote_code=True"):
        nv_reason.NVReason("nvidia/NV-Reason-CT", trust_remote_code=False)
    with pytest.raises(ValueError, match="kind must be one of"):
        nv_reason.NVReason("x", kind="mri")
    vlm = nv_reason.NVReason("nvidia/NV-Reason-CT")
    with pytest.raises(ValueError, match="region must be None or one of"):
        vlm.ask(scan, "x", region="pelvis")
    with pytest.raises(TypeError, match="unexpected arguments"):
        vlm.ask(scan, "x", temperature=1.0)


def test_nv_reason_cxr_takes_an_image_and_stock_classes(fake_transformers, tmp_path):
    pytest.importorskip("PIL")
    vlm = nv_reason.NVReason("nvidia/NV-Reason-CXR-3B")
    assert vlm.kind == "cxr"
    assert fake_transformers["model"] == ("nvidia/NV-Reason-CXR-3B", {"torch_dtype": "float16"})
    assert fake_transformers["processor"] == ("nvidia/NV-Reason-CXR-3B", {})
    xray = np.zeros((32, 24), np.uint8)
    vlm.ask(xray, "Find abnormalities and support devices.")
    processor = fake_transformers["processor_instance"]
    template, process = processor.calls
    assert template[2] == {"add_generation_prompt": True}
    picture = process[1]["images"][0]
    assert picture.size == (24, 32) and picture.mode == "RGB"
    assert template[1][0]["content"][0]["image"] is picture
    with pytest.raises(ValueError, match="region applies to CT"):
        vlm.ask(xray, "x", region="chest")
    with pytest.raises(ValueError, match="uint8"):
        vlm.ask(np.zeros((8, 8), np.float32), "x")


class _Canned(Reasoner):
    def ask(self, image, question, **kwargs):
        kind = "file " + os.path.basename(image) if isinstance(image, str) else "array {}".format(image.shape)
        return Answer(text="{}: {}".format(kind, question), reasoning="r", raw="raw", extras=dict(kwargs))


def test_a_reasoner_works_across_the_bridge_with_arrays_and_paths(scan):
    server = Server(
        framework_handlers(_Canned()), description={"kind": "framework", "role": "reasoner", "name": "fake"}
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        proxy = RemoteReasoner(Connection(server.address))
        answer = proxy.ask(np.zeros((2, 3, 4)), "what?", region="chest")
        assert (answer.text, answer.reasoning, answer.raw) == ("array (2, 3, 4): what?", "r", "raw")
        assert answer.extras == {"region": "chest"}
        assert proxy.ask(scan, "where?").text == "file scan.nii.gz: where?"
        proxy.close()
    finally:
        server.stop()
        thread.join(timeout=5)


def test_cli_ask_and_predict_check_the_role(monkeypatch, scan, capsys):
    monkeypatch.setattr(surgkit, "load", lambda name, **kwargs: _Canned())
    assert main(["ask", "anything", scan, "what is it?", "--kwargs", '{"region": "chest"}']) == 0
    out = capsys.readouterr().out
    assert "[reasoning] r" in out and "file scan.nii.gz: what is it?" in out
    assert main(["ask", "anything", scan, "q", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["text"] == "file scan.nii.gz: q"
    assert main(["predict", "anything", scan]) == 1
    assert "is a reasoner, not a perception model" in capsys.readouterr().err


# -- Cosmos-Tokenizer-Surg ---------------------------------------------------------


class _Session:
    """Mimics the released graphs' shapes: 8x downsampling, two tokens per cell."""

    def __init__(self, path, providers=None):
        self.part = os.path.basename(path).split("_")[0]
        self.providers = providers
        self.rows_dropped = 4 if "540p" in path else 0

    def get_inputs(self):
        return [types.SimpleNamespace(name="x")]

    def run(self, outputs, feed):
        value = feed["x"]
        if self.part == "encoder":
            assert value.dtype == np.float32 and -1.0 <= value.min() and value.max() <= 1.0
            height, width = value.shape[2] // 8, value.shape[3] // 8
            pooled = value[:, :1, : height * 8, : width * 8].reshape(1, 1, height, 8, width, 8).mean((3, 5))
            return [np.repeat(pooled, 16, axis=1)]
        if self.part == "quantizer":
            level = np.rint((value[:, 0] + 1.0) * 127.5).astype(np.int32)
            return [np.stack([level, level], axis=-1)]
        assert value.dtype == np.int32
        grey = value[0, :, :, 0].astype(np.float32) / 127.5 - 1.0
        image = np.repeat(np.repeat(grey, 8, axis=0), 8, axis=1)
        rows = image.shape[0] + (4 if self.rows_dropped else 0)
        image = image[: rows - self.rows_dropped] if self.rows_dropped else image
        return [np.repeat(image[None, None], 3, axis=1)]


@pytest.fixture
def tokenizer(tmp_path, monkeypatch):
    module = types.ModuleType("onnxruntime")
    module.InferenceSession = _Session
    module.get_available_providers = lambda: ["CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    root = tmp_path / "Cosmos-Tokenizer-Surg"
    for name in cosmos_tokenizer.RESOLUTIONS:
        (root / name).mkdir(parents=True)
        for part in ("encoder", "quantizer", "decoder"):
            (root / name / "{}_{}_x.onnx".format(part, name)).write_bytes(b"")
    return cosmos_tokenizer.SurgTokenizer(str(root))


def test_tokenizer_round_trips_a_frame_at_its_own_size(tokenizer):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:, 960:] = 200
    out = tokenizer.predict(frame)
    assert out["tokens"].shape == (135, 240, 2) and out["tokens"].dtype == np.int32
    assert out["reconstruction"].shape == frame.shape and out["reconstruction"].dtype == np.uint8
    assert out["psnr"].shape == (1,) and out["psnr"][0] > 40
    assert tokenizer._sessions["1080p"]["encoder"].providers == ["CPUExecutionProvider"]


def test_tokenizer_picks_the_nearest_resolution_and_restores_the_frame_size(tokenizer):
    frame = np.full((480, 848, 3), 90, np.uint8)
    out = tokenizer.predict(frame)
    assert out["tokens"].shape == (67, 120, 2)          # the 540p grid
    assert out["reconstruction"].shape == (480, 848, 3)
    assert tokenizer.predict(frame, resolution="720p")["tokens"].shape == (90, 160, 2)
    assert set(tokenizer.predict(frame, reconstruct=False)) == {"tokens"}


def test_tokenizer_fills_the_rows_the_540p_decoder_drops(tokenizer):
    tokens = tokenizer.encode(np.full((540, 960, 3), 50, np.uint8))
    assert tokenizer.decode(tokens).shape == (540, 960, 3)
    assert tokenizer.decode(tokens, size=(270, 480)).shape == (270, 480, 3)


def test_tokenizer_decodes_tokens_given_to_predict(tokenizer):
    tokens = tokenizer.predict(np.full((720, 1280, 3), 10, np.uint8), reconstruct=False)["tokens"]
    out = tokenizer.predict(tokens)
    assert set(out) == {"reconstruction"} and out["reconstruction"].shape == (720, 1280, 3)
    assert tokenizer.predict(tokens, size=[90, 160])["reconstruction"].shape == (90, 160, 3)


def test_tokenizer_rejects_bad_input(tokenizer, tmp_path):
    with pytest.raises(ValueError, match="RGB frame uint8"):
        tokenizer.predict(np.zeros((4, 4, 3), np.float32))
    with pytest.raises(ValueError, match="none of the released resolutions"):
        tokenizer.decode(np.zeros((10, 10, 2), np.int32))
    with pytest.raises(TypeError, match="unexpected arguments"):
        tokenizer.predict(np.zeros((540, 960, 3), np.uint8), quality=3)
    with pytest.raises(ValueError, match="resolution must be"):
        cosmos_tokenizer.SurgTokenizer(str(tmp_path), resolution="4k")
    (tmp_path / "empty").mkdir()
    with pytest.raises(SurgKitError, match="not a Cosmos-Tokenizer-Surg checkpoint"):
        cosmos_tokenizer.SurgTokenizer(str(tmp_path / "empty"))


def test_psnr():
    a = np.zeros((4, 4, 3), np.uint8)
    assert cosmos_tokenizer.psnr(a, a) == float("inf")
    assert abs(cosmos_tokenizer.psnr(a, a + 255) - 0.0) < 1e-9


# -- pi ------------------------------------------------------------------------------

FAKE_PI = '''
import json, sys, time

args = sys.argv[1:]
task = args[-1]


def emit(event):
    sys.stdout.write(json.dumps(event) + "\\n")
    sys.stdout.flush()


emit({"type": "session", "version": 3, "id": "session-1", "cwd": "."})
if task == "fail":
    sys.stderr.write("No API key found for the selected model.\\n")
    sys.exit(1)
if task == "hang":
    time.sleep(60)
if task == "model-error":
    emit({"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "error",
                                             "errorMessage": "529 overloaded"}})
    sys.exit(0)
emit({"type": "agent_start"})
emit({"type": "message_end", "message": {"role": "user", "content": task}})
usage = {"input": 100, "output": 20, "cost": {"total": 0.25}}
emit({"type": "message_end", "message": {
    "role": "assistant", "model": "test-model", "provider": "test", "usage": usage, "stopReason": "toolUse",
    "content": [{"type": "text", "text": "Let me look."},
                {"type": "toolCall", "id": "c1", "name": "bash", "arguments": {"command": "surgkit doctor"}}]}})
emit({"type": "tool_execution_start", "toolCallId": "c1", "toolName": "bash", "args": {"command": "surgkit doctor"}})
emit({"type": "tool_execution_end", "toolCallId": "c1", "toolName": "bash", "isError": False,
      "result": {"content": [{"type": "text", "text": "Every backend\\nis reachable."}]}})
emit({"type": "tool_execution_start", "toolCallId": "c2", "toolName": "read", "args": {"path": "missing.txt"}})
emit({"type": "tool_execution_end", "toolCallId": "c2", "toolName": "read", "isError": True,
      "result": {"content": [{"type": "text", "text": "no such file"}]}})
emit({"type": "turn_end"})
sys.stdout.write("this line is not JSON\\n")
emit({"type": "message_end", "message": {
    "role": "assistant", "model": "test-model", "provider": "test", "usage": usage, "stopReason": "stop",
    "content": [{"type": "thinking", "thinking": "hidden"},
                {"type": "text", "text": "ARGS " + json.dumps(args[:-1])}]}})
emit({"type": "turn_end"})
emit({"type": "agent_settled", "aborted": False})
'''


@pytest.fixture
def fake_pi(tmp_path):
    script = tmp_path / "pi"
    script.write_text("#!{}\n{}".format(sys.executable, textwrap.dedent(FAKE_PI)))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def test_pi_runs_a_task_and_reports_answer_log_and_totals(fake_pi):
    agent = pi.PiAgent(executable=fake_pi)
    events = []
    result = agent.run("check the backends", on_event=events.append)
    assert result.answer.startswith("ARGS ")
    assert result.log == [
        'bash: {"command": "surgkit doctor"}',
        "  -> Every backend is reachable.",
        'read: {"path": "missing.txt"}',
        "  -> ERROR no such file",
    ]
    extras = result.extras
    assert (extras["tool_calls"], extras["tool_errors"], extras["turns"]) == (2, 1, 2)
    assert extras["usage"] == {"input": 200, "output": 40, "cost": 0.5}
    assert (extras["model"], extras["provider"], extras["session_id"]) == ("test-model", "test", "session-1")
    assert extras["exit_status"] == 0 and "error" not in extras
    assert [e["type"] for e in events][:2] == ["session", "agent_start"]


def test_pi_is_started_with_only_what_was_asked_for(fake_pi, tmp_path):
    passed = json.loads(pi.PiAgent(executable=fake_pi).run("x").answer[5:])
    assert passed[:3] == ["--mode", "json", "--no-session"]
    assert {"--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files"} <= set(passed)
    assert passed[passed.index("--skill") + 1] == pi.bundled_skill_path()
    assert passed[-1] == "--"

    note = tmp_path / "note.txt"
    note.write_text("n")
    agent = pi.PiAgent(
        executable=fake_pi, model="sonnet", provider="anthropic", thinking="high", tools=["read", "ls"],
        skills=[], system_prompt="Be brief.", discover=True, agent_dir=str(tmp_path), cwd=str(tmp_path),
        extra_args=["--offline"],
    )
    passed = json.loads(agent.run("x", files=[str(note)]).answer[5:])
    assert passed == [
        "--mode", "json", "--no-session", "--provider", "anthropic", "--model", "sonnet",
        "--thinking", "high", "--tools", "read,ls", "--append-system-prompt", "Be brief.",
        "--agent-dir", str(tmp_path), "--offline", "--", "@" + str(note),
    ]
    assert "--no-tools" in pi.PiAgent(executable=fake_pi, tools=[]).command("x")


def test_pi_failures_are_reported_with_their_cause(fake_pi, tmp_path):
    agent = pi.PiAgent(executable=fake_pi)
    with pytest.raises(SurgKitError, match="exit status 1.*No API key found"):
        agent.run("fail")
    with pytest.raises(SurgKitError, match="529 overloaded"):
        agent.run("model-error")
    with pytest.raises(SurgKitError, match="did not finish within 1 s"):
        agent.run("hang", timeout=1)
    with pytest.raises(SurgKitError, match="no such file to attach"):
        agent.run("x", files=[str(tmp_path / "absent")])
    with pytest.raises(TypeError, match="unexpected arguments"):
        agent.run("x", verbose=True)


def test_pi_must_be_installed_and_its_inputs_must_exist(fake_pi, tmp_path, monkeypatch):
    monkeypatch.delenv("SURGKIT_PI_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))
    with pytest.raises(SurgKitError, match="cannot find the pi executable"):
        pi.PiAgent()
    assert next(f for f in surgkit.list_frameworks() if f["name"] == "pi")["available"] is False
    monkeypatch.setenv("SURGKIT_PI_BIN", fake_pi)
    assert pi.PiAgent().executable == fake_pi
    assert next(f for f in surgkit.list_frameworks() if f["name"] == "pi")["available"] is True
    with pytest.raises(SurgKitError, match="no skill at"):
        pi.PiAgent(skills=[str(tmp_path / "no-skill")])
    with pytest.raises(SurgKitError, match="working directory"):
        pi.PiAgent(cwd=str(tmp_path / "no-dir"))


def test_the_bundled_skill_is_a_valid_agent_skill_and_names_real_commands():
    path = os.path.join(pi.bundled_skill_path(), "SKILL.md")
    text = open(path).read()
    assert text.startswith("---\n")
    front, _, body = text[4:].partition("\n---\n")
    fields = dict(line.split(": ", 1) for line in front.splitlines() if ": " in line)
    assert fields["name"] == "surgkit"
    assert 20 < len(fields["description"]) <= 1024
    # Every `surgkit <command>` the skill teaches must exist.
    from surgkit.cli import build_parser

    known = set(build_parser()._subparsers._group_actions[0].choices)
    taught = {line.split()[1] for line in body.splitlines() if line.startswith("surgkit ")}
    assert taught and taught <= known, taught - known


def test_cli_agent_prints_the_log_and_the_answer(fake_pi, monkeypatch, capsys):
    monkeypatch.setenv("SURGKIT_PI_BIN", fake_pi)
    assert main(["agent", "pi", "check the backends", "--load-kwargs", '{"skills": []}']) == 0
    out = capsys.readouterr().out
    assert "  bash: " in out and out.rstrip().splitlines()[-1].startswith("ARGS ")
    assert main(["agent", "pi", "fail"]) == 1
    assert "pi failed" in capsys.readouterr().err
