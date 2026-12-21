"""Adapter for pi, the open-source terminal agent harness.

https://github.com/earendil-works/pi (https://pi.dev) -- a minimal agent loop
around a language model with four tools: read, write and edit files, and run
shell commands.  It is not a medical system; what makes it useful here is that
it can *drive SurgKit*: give it SurgKit's skill (bundled, and loaded by
default) and it runs benchmarks, inspects datasets and calls the vision models
through the ``surgkit`` command, then reports what it found.

The adapter runs pi once per task in its JSON mode
(``pi --mode json --no-session ... -- <task>``), reads the event stream, and
returns the final answer with a log of every tool call.  It was written
against pi 1.10.0.

What you must provide and know:

* ``pi`` itself (``npm install -g --ignore-scripts @earendil-works/pi-coding-agent``,
  Node.js 22.19 or newer) and credentials for a model provider, set up the way
  pi documents (``pi auth login <provider>`` or the provider's API-key
  environment variable).  SurgKit neither stores nor forwards credentials.
* **pi executes shell commands and edits files with your permissions, without
  asking.**  Run it in a container or a throwaway working directory (``cwd``),
  and restrict its tools (``tools=["read", "grep", "find", "ls"]`` gives a
  read-only agent) when the task allows.
* The model's answers are a model's answers.  Nothing here validates them.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from ..errors import SurgKitError
from .base import Agent, AgentResult

#: Name that stands for the skill bundled with SurgKit in the ``skills`` argument.
BUNDLED_SKILL = "surgkit"


def bundled_skill_path() -> str:
    """Directory of the Agent Skill that teaches an agent to use SurgKit."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills", "surgkit")


def find_executable(executable: Optional[str] = None) -> str:
    """Locate pi: the argument, else ``$SURGKIT_PI_BIN``, else ``pi`` on the PATH."""
    candidate = executable or os.environ.get("SURGKIT_PI_BIN") or "pi"
    found = shutil.which(os.path.expanduser(candidate))
    if not found:
        raise SurgKitError(
            "cannot find the pi executable ({!r}). Install it with\n"
            "  npm install -g --ignore-scripts @earendil-works/pi-coding-agent\n"
            "or point $SURGKIT_PI_BIN at it; see docs/agent_tools.md#pi".format(candidate)
        )
    return found


class PiAgent(Agent):
    """pi as a SurgKit agent.

    Parameters
    ----------
    executable:
        Path or name of the ``pi`` program; default ``$SURGKIT_PI_BIN`` or
        ``pi`` on the PATH.
    model, provider, thinking:
        Passed to pi's ``--model``, ``--provider`` and ``--thinking``; without
        them pi uses its configured default.
    tools:
        Allow-list of pi tools (``--tools``); default: pi's own default set
        (read, bash, edit, write).
    skills:
        Skills to load: paths of skill directories, or ``"surgkit"`` for the
        one bundled with SurgKit (the default).  Skills pi discovers in its
        own configuration are not loaded unless ``discover=True``.
    system_prompt:
        Text appended to pi's system prompt.
    cwd:
        Working directory of the agent; it reads and writes files there.
    discover:
        Let pi load the extensions, skills, prompt templates and context
        files it finds in its configuration and in ``cwd``.  Off by default,
        so that a run depends only on what is passed here.
    timeout:
        Seconds one task may take before pi is stopped.
    env:
        Extra environment variables for pi (for example a provider's key).
    extra_args:
        Further command-line options, passed through unchanged.
    """

    def __init__(
        self,
        *,
        executable: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        thinking: Optional[str] = None,
        tools: Optional[Sequence[str]] = None,
        skills: Sequence[str] = (BUNDLED_SKILL,),
        system_prompt: Optional[str] = None,
        cwd: Optional[str] = None,
        agent_dir: Optional[str] = None,
        discover: bool = False,
        timeout: float = 1800.0,
        env: Optional[Mapping[str, str]] = None,
        extra_args: Sequence[str] = (),
    ) -> None:
        self.executable = find_executable(executable)
        self.cwd = os.path.abspath(os.path.expanduser(cwd)) if cwd else None
        if self.cwd and not os.path.isdir(self.cwd):
            raise SurgKitError("the working directory {} does not exist".format(self.cwd))
        self.timeout = float(timeout)
        self._env = {str(k): str(v) for k, v in dict(env or {}).items()}
        options: List[str] = ["--mode", "json", "--no-session"]
        if provider:
            options += ["--provider", str(provider)]
        if model:
            options += ["--model", str(model)]
        if thinking:
            options += ["--thinking", str(thinking)]
        if tools is not None:
            options += ["--tools", ",".join(tools)] if tools else ["--no-tools"]
        if not discover:
            options += ["--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files"]
        for skill in skills:
            path = bundled_skill_path() if skill == BUNDLED_SKILL else os.path.abspath(os.path.expanduser(skill))
            if not os.path.exists(path):
                raise SurgKitError("no skill at {}".format(path))
            options += ["--skill", path]
        if system_prompt:
            options += ["--append-system-prompt", str(system_prompt)]
        if agent_dir:
            options += ["--agent-dir", os.path.abspath(os.path.expanduser(agent_dir))]
        options += [str(a) for a in extra_args]
        self._options = options

    def command(self, task: str, files: Sequence[str] = ()) -> List[str]:
        """The command line a task is run with."""
        attached = ["@" + os.path.abspath(os.path.expanduser(f)) for f in files]
        return [self.executable, *self._options, "--", *attached, str(task)]

    def run(
        self,
        task: str,
        *,
        files: Sequence[str] = (),
        timeout: Optional[float] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Run one task to completion.

        ``files`` are text files or images to attach to the prompt.
        ``on_event`` is called with every event of pi's JSON stream as it
        arrives, for live progress.

        The result's ``log`` has one line per tool call and its outcome;
        ``extras`` holds the model, token usage and cost as pi reports them,
        the number of tool calls and the exit status.
        """
        if kwargs:
            raise TypeError("unexpected arguments: {}".format(", ".join(sorted(kwargs))))
        for name in files:
            if not os.path.exists(os.path.expanduser(name)):
                raise SurgKitError("no such file to attach: {}".format(name))
        limit = float(timeout or self.timeout)
        environment = dict(os.environ)
        environment.update(self._env)
        started = time.time()
        try:
            process = subprocess.Popen(
                self.command(task, files),
                cwd=self.cwd,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise SurgKitError("cannot start pi ({})".format(exc)) from None
        stderr_chunks: List[bytes] = []
        drain = threading.Thread(target=lambda: stderr_chunks.append(process.stderr.read()), daemon=True)
        drain.start()
        timed_out = threading.Event()

        def stop() -> None:
            timed_out.set()
            process.kill()

        timer = threading.Timer(limit, stop)
        timer.start()
        reader = _EventReader(on_event)
        try:
            # pi frames records with LF only; iterating the binary pipe splits on LF.
            for line in process.stdout:
                reader.feed(line)
            status = process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
                process.wait()
            drain.join(timeout=5)
        stderr = b"".join(stderr_chunks).decode("utf-8", "replace").strip()
        if timed_out.is_set():
            raise SurgKitError(
                "pi did not finish within {:.0f} s; {} tool calls so far".format(limit, reader.tool_calls)
            )
        if not reader.answer and (status != 0 or reader.error):
            raise SurgKitError(
                "pi failed (exit status {}): {}".format(
                    status, reader.error or _tail(stderr) or "no output"
                )
            )
        extras: Dict[str, Any] = {
            "exit_status": status,
            "tool_calls": reader.tool_calls,
            "tool_errors": reader.tool_errors,
            "turns": reader.turns,
            "usage": reader.usage,
            "wall_time_s": round(time.time() - started, 3),
        }
        for key in ("model", "provider", "session_id"):
            if getattr(reader, key):
                extras[key] = getattr(reader, key)
        if reader.error:
            extras["error"] = reader.error
        if reader.aborted:
            extras["aborted"] = True
        if stderr:
            extras["stderr"] = _tail(stderr, 2000)
        return AgentResult(answer=reader.answer, log=reader.log, extras=extras)


class _EventReader:
    """Folds pi's JSONL event stream into an answer, a log and totals."""

    def __init__(self, on_event: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self._on_event = on_event
        self.answer = ""
        self.log: List[str] = []
        self.tool_calls = 0
        self.tool_errors = 0
        self.turns = 0
        self.usage: Dict[str, float] = {"input": 0, "output": 0, "cost": 0.0}
        self.model = ""
        self.provider = ""
        self.session_id = ""
        self.error = ""
        self.aborted = False

    def feed(self, line: bytes) -> None:
        text = line.decode("utf-8", "replace").rstrip("\r\n")
        if not text:
            return
        try:
            event = json.loads(text)
        except ValueError:
            return  # stdout is reserved for JSONL; anything else is not ours to interpret
        if not isinstance(event, dict):
            return
        if self._on_event is not None:
            self._on_event(event)
        kind = event.get("type")
        if kind == "session":
            self.session_id = str(event.get("id", ""))
        elif kind == "turn_end":
            self.turns += 1
        elif kind == "message_end":
            self._message(event.get("message") or {})
        elif kind == "tool_execution_start":
            self.tool_calls += 1
            self.log.append("{}: {}".format(event.get("toolName", "tool"), _brief(event.get("args"))))
        elif kind == "tool_execution_end":
            failed = bool(event.get("isError"))
            self.tool_errors += int(failed)
            self.log.append(
                "  -> {}{}".format("ERROR " if failed else "", _brief(_result_text(event.get("result"))))
            )
        elif kind == "agent_settled":
            self.aborted = bool(event.get("aborted"))

    def _message(self, message: Dict[str, Any]) -> None:
        if message.get("role") != "assistant":
            return
        self.model = str(message.get("model") or self.model)
        self.provider = str(message.get("provider") or self.provider)
        usage = message.get("usage") or {}
        self.usage["input"] += usage.get("input") or 0
        self.usage["output"] += usage.get("output") or 0
        self.usage["cost"] += (usage.get("cost") or {}).get("total") or 0.0
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        if text.strip():
            self.answer = text.strip()  # the last assistant text is the answer
        if message.get("stopReason") == "error":
            self.error = str(message.get("errorMessage") or "the model call failed")
        elif message.get("stopReason") == "stop":
            self.error = ""


def _result_text(result: Any) -> str:
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            return " ".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return "" if result is None else str(result)


def _brief(value: Any, limit: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _tail(text: str, limit: int = 600) -> str:
    return text if len(text) <= limit else "..." + text[-limit:]
