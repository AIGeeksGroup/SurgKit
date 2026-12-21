"""The pi adapter against the real ``pi`` program.

No model provider is contacted: pi is pointed at a scripted server on
localhost that speaks the OpenAI chat-completions streaming protocol.  It
first asks for a shell command and then answers, so the test covers the whole
loop: pi's JSON event stream, a real tool execution, and the final answer.

Runs when ``pi`` is on the PATH or named by ``$SURGKIT_PI_BIN``.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import surgkit

pytestmark = pytest.mark.backend("pi")

MARKER = "surgkit-pi-roundtrip"


def _chunk(delta, finish=None):
    body = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "scripted",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return "data: {}\n\n".format(json.dumps(body)).encode()


class _Scripted(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *args):  # keep the test output quiet
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length) or b"{}")
        type(self).requests.append(request)
        used_tool = any(m.get("role") == "tool" for m in request.get("messages", []))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if not used_tool:
            call = {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": "echo " + MARKER})},
            }
            self.wfile.write(_chunk({"role": "assistant", "content": None, "tool_calls": [call]}))
            self.wfile.write(_chunk({}, "tool_calls"))
        else:
            self.wfile.write(_chunk({"role": "assistant", "content": "The command printed "}))
            self.wfile.write(_chunk({"content": MARKER + "."}))
            self.wfile.write(_chunk({}, "stop"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@pytest.fixture
def scripted_model(tmp_path):
    _Scripted.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Scripted)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    zero = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
    (agent_dir / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "scripted": {
                        "baseUrl": "http://127.0.0.1:{}/v1".format(server.server_address[1]),
                        "api": "openai-completions",
                        "apiKey": "not-a-real-key",
                        "models": [{"id": "scripted", "cost": zero}],
                    }
                }
            }
        )
    )
    yield str(agent_dir)
    server.shutdown()
    server.server_close()


def test_pi_runs_a_tool_and_answers(scripted_model, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    events = []
    agent = surgkit.load(
        "pi",
        provider="scripted",
        model="scripted",
        agent_dir=scripted_model,
        cwd=str(work),
        extra_args=["--offline"],
        timeout=120,
    )
    result = agent.run("Run the command and tell me what it printed.", on_event=events.append)
    assert result.answer == "The command printed {}.".format(MARKER)
    assert result.extras["tool_calls"] == 1 and result.extras["tool_errors"] == 0
    assert result.extras["exit_status"] == 0
    assert result.extras["model"] == "scripted"
    # The log shows the call and what the real shell returned.
    assert result.log[0].startswith("bash:") and MARKER in result.log[0]
    assert MARKER in result.log[1]
    assert {e["type"] for e in events} >= {"session", "agent_start", "tool_execution_end", "agent_settled"}
    # The bundled skill was offered to the model.
    system = json.dumps(_Scripted.requests[0]["messages"][0])
    assert "surgkit" in system and "SKILL.md" in system


def test_pi_reports_a_missing_model_clearly(tmp_path):
    empty = tmp_path / "agent"
    empty.mkdir()
    agent = surgkit.load(
        "pi", provider="nowhere", model="none", agent_dir=str(empty), extra_args=["--offline"], timeout=60
    )
    with pytest.raises(surgkit.SurgKitError, match="pi failed"):
        agent.run("hello")
