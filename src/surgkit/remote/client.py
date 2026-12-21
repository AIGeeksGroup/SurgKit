"""Client side of the bridge: local objects that forward to a worker.

``RemoteEnv`` is a :class:`~surgkit.simulators.base.SurgEnv` and the
``Remote*`` framework classes implement the role interfaces, so code written
against SurgKit does not know or care whether a backend runs in this process.
"""

from __future__ import annotations

import os
import socket
import threading
from typing import Any, Dict, Optional

import numpy as np

from ..errors import RemoteError, SurgKitError
from ..frameworks.base import Agent, AgentResult, Answer, Perception, Policy, Reasoner, WorldModel
from ..simulators.base import SurgEnv
from ..types import EnvSpec
from . import protocol


class Connection:
    """A request/reply connection to a :class:`~surgkit.remote.server.Server`."""

    def __init__(
        self,
        address: Any,
        *,
        token: Optional[str] = None,
        connect_timeout: float = 30.0,
        call_timeout: Optional[float] = None,
    ) -> None:
        host, port = protocol.parse_address(address) if isinstance(address, str) else address
        self.address = (host, int(port))
        self._lock = threading.Lock()
        self._next_id = 0
        try:
            self._sock = socket.create_connection(self.address, timeout=connect_timeout)
        except OSError as exc:
            raise SurgKitError(
                "cannot connect to a SurgKit worker at {}:{} ({})".format(host, port, exc)
            ) from None
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.settimeout(call_timeout)
        self.description: Dict[str, Any] = self._request({"method": "__hello__", "token": token})

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self._request({"method": method, "args": list(args), "kwargs": kwargs})

    def _request(self, message: Dict[str, Any]) -> Any:
        with self._lock:
            if self._sock is None:
                raise SurgKitError("the connection to the worker is closed")
            self._next_id += 1
            message["id"] = self._next_id
            try:
                protocol.send(self._sock, message)
                reply = protocol.recv(self._sock)
            except socket.timeout:
                self._close_socket()
                raise SurgKitError(
                    "the worker at {}:{} did not answer in time".format(*self.address)
                ) from None
            except (ConnectionError, OSError) as exc:
                self._close_socket()
                raise SurgKitError(
                    "lost the connection to the worker at {}:{} ({}); "
                    "if SurgKit started it, see its log file".format(
                        self.address[0], self.address[1], exc
                    )
                ) from None
        if not reply.get("ok"):
            error = reply.get("error") or {}
            raise RemoteError(
                str(error.get("type", "Error")),
                str(error.get("message", "")),
                str(error.get("traceback", "")),
            )
        return reply.get("result")

    def shutdown_server(self) -> None:
        """Ask the worker to exit; errors are ignored (it may be gone already)."""
        try:
            self._request({"method": "__shutdown__"})
        except SurgKitError:
            pass

    def _close_socket(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            self._close_socket()

    @property
    def closed(self) -> bool:
        return self._sock is None


class _Remote:
    """Shared lifetime handling: a connection and, optionally, the worker we started."""

    def _init_remote(self, connection: Connection, process: Any = None) -> None:
        self._connection = connection
        self._process = process
        self._closed = False

    def _expect(self, kind: str, role: Optional[str] = None) -> None:
        described = self._connection.description
        if described.get("kind") != kind or (role and described.get("role") != role):
            got = described.get("role") or described.get("kind")
            self._connection.close()
            raise SurgKitError(
                "the worker at {}:{} serves a {}, not a {}".format(
                    self._connection.address[0], self._connection.address[1], got, role or kind
                )
            )

    def _close_remote(self) -> None:
        if self._closed:
            return
        self._closed = True
        connection = self._connection
        if not connection.closed:
            try:
                connection.call("close")
            except SurgKitError:
                pass
            if self._process is not None:
                connection.shutdown_server()
        connection.close()
        if self._process is not None:
            self._process.stop()

    def __del__(self) -> None:  # best effort; close() is the supported way
        try:
            self._close_remote()
        except Exception:
            pass


class RemoteEnv(_Remote, SurgEnv):
    """An environment that runs in a worker process."""

    def __init__(self, connection: Connection, process: Any = None) -> None:
        self._init_remote(connection, process)
        self._expect("simulator")
        self.spec = EnvSpec.from_dict(connection.call("spec"))

    def reset(self, *, seed=None, options=None):
        obs, info = self._connection.call("reset", seed=seed, options=options)
        # The worker may refine the spec at the first reset (observation shapes).
        self.spec = EnvSpec.from_dict(self._connection.call("spec"))
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self._connection.call(
            "step", np.asarray(action, dtype=np.float32)
        )
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        return self._connection.call("render")

    def oracle_action(self):
        return self._connection.call("oracle_action")

    def close(self):
        self._close_remote()


class RemotePolicy(_Remote, Policy):
    def __init__(self, connection: Connection, process: Any = None) -> None:
        self._init_remote(connection, process)
        self._expect("framework", "policy")
        self.name = str(connection.description.get("name", ""))
        if "properties" in connection.description.get("methods", ()):
            for key, value in connection.call("properties").items():
                setattr(self, key, value)

    def bind_spec(self, spec: EnvSpec) -> None:
        self.spec = spec
        self._connection.call("bind_spec", spec.to_dict())

    def reset(self) -> None:
        self._connection.call("reset")

    def act(self, obs):
        return self._connection.call("act", obs)

    def close(self) -> None:
        self._close_remote()


class RemoteWorldModel(_Remote, WorldModel):
    def __init__(self, connection: Connection, process: Any = None) -> None:
        self._init_remote(connection, process)
        self._expect("framework", "world_model")
        self.name = str(connection.description.get("name", ""))
        properties = connection.call("properties")
        self.frames_per_action = properties.get("frames_per_action")
        self.actions_per_call = properties.get("actions_per_call")

    def generate(self, frames, actions, *, prompt=None, seed=None):
        return self._connection.call(
            "generate",
            np.asarray(frames, dtype=np.uint8),
            np.asarray(actions, dtype=np.float32),
            prompt=prompt,
            seed=seed,
        )

    def close(self) -> None:
        self._close_remote()


class RemotePerception(_Remote, Perception):
    def __init__(self, connection: Connection, process: Any = None) -> None:
        self._init_remote(connection, process)
        self._expect("framework", "perception")
        self.name = str(connection.description.get("name", ""))

    def predict(self, image, **kwargs):
        return self._connection.call("predict", _image_argument(image), **kwargs)

    def close(self) -> None:
        self._close_remote()


class RemoteReasoner(_Remote, Reasoner):
    def __init__(self, connection: Connection, process: Any = None) -> None:
        self._init_remote(connection, process)
        self._expect("framework", "reasoner")
        self.name = str(connection.description.get("name", ""))

    def ask(self, image, question: str, **kwargs: Any) -> Answer:
        return Answer.from_dict(
            self._connection.call("ask", _image_argument(image), str(question), **kwargs)
        )

    def close(self) -> None:
        self._close_remote()


def _image_argument(image: Any) -> Any:
    """An image as it travels to the worker: the array, or the absolute path of a file.

    A path is sent as text, so the worker must see the same file system (it
    does when SurgKit started it on this machine).
    """
    if isinstance(image, (str, os.PathLike)):
        return os.path.abspath(os.path.expanduser(os.fspath(image)))
    return np.asarray(image)


class RemoteAgent(_Remote, Agent):
    def __init__(self, connection: Connection, process: Any = None) -> None:
        self._init_remote(connection, process)
        self._expect("framework", "agent")
        self.name = str(connection.description.get("name", ""))

    def run(self, task: str, **kwargs: Any) -> AgentResult:
        return AgentResult.from_dict(self._connection.call("run", task, **kwargs))

    def close(self) -> None:
        self._close_remote()


REMOTE_FRAMEWORKS = {
    "policy": RemotePolicy,
    "world_model": RemoteWorldModel,
    "perception": RemotePerception,
    "reasoner": RemoteReasoner,
    "agent": RemoteAgent,
}
