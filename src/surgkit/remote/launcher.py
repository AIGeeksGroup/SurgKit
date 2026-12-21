"""Start a worker with another Python interpreter and wait until it listens."""

from __future__ import annotations

import atexit
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
import weakref
from typing import Any, Dict, Optional, Tuple

from ..errors import SurgKitError

_LIVE: "weakref.WeakSet[WorkerProcess]" = weakref.WeakSet()


class WorkerProcess:
    """A worker subprocess that SurgKit started and is responsible for stopping."""

    def __init__(self, popen: subprocess.Popen, log_path: str, workdir: str) -> None:
        self.popen = popen
        self.log_path = log_path
        self._workdir = workdir
        _LIVE.add(self)

    @property
    def running(self) -> bool:
        return self.popen.poll() is None

    def log_tail(self, lines: int = 40) -> str:
        try:
            with open(self.log_path, "r", errors="replace") as handle:
                return "".join(handle.readlines()[-lines:])
        except OSError:
            return ""

    def stop(self, timeout: float = 20.0) -> None:
        """Wait for the worker to exit; terminate, then kill, if it does not."""
        if self.popen.poll() is None:
            try:
                self.popen.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.popen.terminate()
                try:
                    self.popen.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    self.popen.kill()
                    self.popen.wait()
        self._cleanup()

    def kill(self) -> None:
        if self.popen.poll() is None:
            self.popen.kill()
            try:
                self.popen.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                pass
        self._cleanup()

    def _cleanup(self) -> None:
        # Keep the log of a worker that failed; remove the rest.
        if self.popen.returncode == 0:
            for name in ("ready.json", "worker.log"):
                try:
                    os.remove(os.path.join(self._workdir, name))
                except OSError:
                    pass
            try:
                os.rmdir(self._workdir)
            except OSError:
                pass


@atexit.register
def _kill_stray_workers() -> None:
    for worker in list(_LIVE):
        try:
            worker.kill()
        except Exception:
            pass


def _source_root() -> str:
    """Directory that contains the ``surgkit`` package of this process."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(here))


def start_worker(
    python: str,
    kind: str,
    target: str,
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
    timeout: float = 900.0,
) -> Tuple[WorkerProcess, Tuple[str, int], str]:
    """Run ``python -m surgkit.remote.worker`` and wait for it to listen.

    ``kind`` is ``"simulator"`` or ``"framework"`` and ``target`` the
    environment id or framework name to create there.  The worker's interpreter
    does not need SurgKit installed: this process's copy is put on its
    ``PYTHONPATH`` (the core needs only NumPy).

    Returns the process, its ``(host, port)`` and the token a client must send.
    """
    try:
        payload = json.dumps(kwargs or {})
    except TypeError as exc:
        raise SurgKitError(
            "arguments for a backend in another process must be JSON values "
            "(numbers, strings, lists, dicts): {}".format(exc)
        ) from None

    workdir = tempfile.mkdtemp(prefix="surgkit-worker-")
    ready_path = os.path.join(workdir, "ready.json")
    log_path = os.path.join(workdir, "worker.log")
    token = secrets.token_hex(16)

    child_env = dict(os.environ)
    child_env.update(env or {})
    child_env["SURGKIT_WORKER_TOKEN"] = token
    child_env["PYTHONUNBUFFERED"] = "1"
    paths = [_source_root()]
    if child_env.get("PYTHONPATH"):
        paths.append(child_env["PYTHONPATH"])
    child_env["PYTHONPATH"] = os.pathsep.join(paths)

    command = [
        python,
        "-m",
        "surgkit.remote.worker",
        "--kind",
        kind,
        "--id",
        target,
        "--kwargs-json",
        payload,
        "--ready-file",
        ready_path,
        "--exit-on-disconnect",
    ]
    try:
        log = open(log_path, "wb")
        popen = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=child_env,
            cwd=cwd,
        )
        log.close()
    except OSError as exc:
        raise SurgKitError("cannot start a worker with {!r}: {}".format(python, exc)) from None

    worker = WorkerProcess(popen, log_path, workdir)
    deadline = time.monotonic() + timeout
    while True:
        if os.path.exists(ready_path):
            try:
                with open(ready_path, "r") as handle:
                    ready = json.load(handle)
            except (OSError, ValueError):
                ready = None  # still being written
            if ready is not None:
                if "error" in ready:
                    worker.kill()
                    raise SurgKitError(
                        "the worker for {} failed to start ({}):\n{}".format(
                            target, python, ready["error"]
                        )
                    )
                return worker, (str(ready["host"]), int(ready["port"])), token
        if popen.poll() is not None:
            tail = worker.log_tail()
            raise SurgKitError(
                "the worker for {} exited with code {} before it was ready.\n"
                "Command: {}\nLog: {}\n--- last lines ---\n{}".format(
                    target, popen.returncode, " ".join(command[:6]), log_path, tail
                )
            )
        if time.monotonic() > deadline:
            worker.kill()
            raise SurgKitError(
                "the worker for {} was not ready after {:.0f} s; log: {}".format(
                    target, timeout, log_path
                )
            )
        time.sleep(0.05)


def same_interpreter(python: str) -> bool:
    """Whether ``python`` belongs to the environment running this process.

    Two interpreters are the same environment when they sit in the same
    ``bin`` directory.  Symbolic links are deliberately *not* resolved: every
    virtual environment's ``bin/python`` links to the same base interpreter,
    yet each is a different environment.
    """
    here = os.path.dirname(os.path.abspath(sys.executable))
    there = os.path.dirname(os.path.abspath(os.path.expanduser(python)))
    return here == there
