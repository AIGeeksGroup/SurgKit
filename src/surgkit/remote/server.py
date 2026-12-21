"""Serve one environment or framework to clients in other processes.

The server runs in the calling thread and handles one request at a time, which
is what simulators need (Isaac Sim must be driven from the thread that created
it) and is enough for a GPU model.  Several clients may stay connected; their
requests are served in arrival order.
"""

from __future__ import annotations

import hmac
import selectors
import socket
import traceback
from typing import Any, Callable, Dict, Optional

import numpy as np

from ..types import EnvSpec
from . import protocol


def env_handlers(env: Any) -> Dict[str, Callable[..., Any]]:
    """The calls a remote client may make on an environment."""

    def reset(seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = env.reset(seed=seed, options=options)
        return [obs, protocol.sanitize(info)]

    def step(action):
        obs, reward, terminated, truncated, info = env.step(np.asarray(action, dtype=np.float32))
        return [obs, float(reward), bool(terminated), bool(truncated), protocol.sanitize(info)]

    return {
        "spec": lambda: env.spec.to_dict(),
        "reset": reset,
        "step": step,
        "render": lambda: env.render(),
        "oracle_action": lambda: np.asarray(env.oracle_action(), dtype=np.float32),
        "close": lambda: env.close(),
    }


#: Attributes of a policy that its remote stand-in mirrors.
POLICY_PROPERTIES = ("action_horizon", "action_offsets", "action_keys")


def framework_handlers(framework: Any) -> Dict[str, Callable[..., Any]]:
    """The calls a remote client may make on a framework, by role."""
    role = framework.role
    handlers: Dict[str, Callable[..., Any]] = {"close": lambda: framework.close()}
    if role == "policy":
        handlers.update(
            bind_spec=lambda spec: framework.bind_spec(EnvSpec.from_dict(spec)),
            reset=lambda: framework.reset(),
            act=lambda obs: np.asarray(framework.act(obs), dtype=np.float32),
            properties=lambda: {
                name: protocol.sanitize(getattr(framework, name))
                for name in POLICY_PROPERTIES
                if getattr(framework, name, None) is not None
            },
        )
    elif role == "world_model":
        handlers.update(
            generate=lambda frames, actions, prompt=None, seed=None: framework.generate(
                frames, actions, prompt=prompt, seed=seed
            ),
            properties=lambda: {
                "frames_per_action": framework.frames_per_action,
                "actions_per_call": framework.actions_per_call,
            },
        )
    elif role == "perception":
        handlers.update(
            predict=lambda image, **kwargs: protocol.sanitize(framework.predict(image, **kwargs))
        )
    elif role == "reasoner":
        handlers.update(
            ask=lambda image, question, **kwargs: framework.ask(image, question, **kwargs).to_dict()
        )
    elif role == "agent":
        handlers.update(run=lambda task, **kwargs: framework.run(task, **kwargs).to_dict())
    else:
        raise ValueError("cannot serve a framework with role {!r}".format(role))
    return handlers


class Server:
    """A request/reply server over TCP for one set of handlers."""

    def __init__(
        self,
        handlers: Dict[str, Callable[..., Any]],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: Optional[str] = None,
        description: Optional[Dict[str, Any]] = None,
        exit_on_disconnect: bool = False,
    ) -> None:
        self._handlers = dict(handlers)
        self._token = token
        self._description = dict(description or {})
        self._exit_on_disconnect = exit_on_disconnect
        self._selector = selectors.DefaultSelector()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind((host, port))
        self._listener.listen(16)
        self._selector.register(self._listener, selectors.EVENT_READ, None)
        self._authorized = set()
        self._had_client = False
        self._running = False

    @property
    def address(self) -> tuple:
        """``(host, port)`` the server listens on (the port is real even if 0 was asked)."""
        return self._listener.getsockname()[:2]

    def serve_forever(self) -> None:
        self._running = True
        try:
            while self._running:
                for key, _ in self._selector.select(timeout=1.0):
                    if key.fileobj is self._listener:
                        self._accept()
                    else:
                        self._serve_one(key.fileobj)
                if self._exit_on_disconnect and self._had_client and len(self._clients()) == 0:
                    self._running = False
        finally:
            self.close()

    def stop(self) -> None:
        self._running = False

    def close(self) -> None:
        for sock in self._clients():
            self._drop(sock)
        try:
            self._selector.unregister(self._listener)
        except (KeyError, ValueError):
            pass
        self._listener.close()
        self._selector.close()

    # -- internals ---------------------------------------------------------

    def _clients(self) -> list:
        try:
            keys = list(self._selector.get_map().values())
        except (RuntimeError, AttributeError):  # selector already closed
            return []
        return [k.fileobj for k in keys if k.fileobj is not self._listener]

    def _accept(self) -> None:
        sock, _ = self._listener.accept()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._selector.register(sock, selectors.EVENT_READ, None)
        self._had_client = True

    def _drop(self, sock: Any) -> None:
        self._authorized.discard(sock)
        try:
            self._selector.unregister(sock)
        except (KeyError, ValueError):
            pass
        try:
            sock.close()
        except OSError:
            pass

    def _serve_one(self, sock: Any) -> None:
        try:
            request = protocol.recv(sock)
        except (ConnectionError, OSError, protocol.ProtocolError):
            self._drop(sock)
            return
        reply = self._dispatch(sock, request)
        try:
            try:
                protocol.send(sock, reply)
            except protocol.ProtocolError as exc:
                # The handler returned something that cannot be encoded.  Nothing
                # has been written yet (encoding precedes sending), so the client
                # can still be told.
                reply = {
                    "id": reply.get("id"),
                    "ok": False,
                    "error": {"type": "ProtocolError", "message": str(exc), "traceback": ""},
                }
                protocol.send(sock, reply)
        except (ConnectionError, OSError):
            self._drop(sock)

    def _dispatch(self, sock: Any, request: Any) -> Dict[str, Any]:
        request_id = request.get("id") if isinstance(request, dict) else None
        try:
            if not isinstance(request, dict) or "method" not in request:
                raise protocol.ProtocolError("a request must be a dict with a 'method'")
            method = request["method"]
            args = request.get("args") or []
            kwargs = request.get("kwargs") or {}
            if method == "__hello__":
                if self._token is not None:
                    given = str(request.get("token") or "")
                    if not hmac.compare_digest(given, self._token):
                        raise PermissionError("wrong or missing token")
                self._authorized.add(sock)
                result = dict(self._description)
                result["protocol"] = protocol.PROTOCOL_VERSION
                result["methods"] = sorted(self._handlers)
                return {"id": request_id, "ok": True, "result": result}
            if self._token is not None and sock not in self._authorized:
                raise PermissionError("say __hello__ with the token first")
            if method == "__shutdown__":
                self._running = False
                return {"id": request_id, "ok": True, "result": None}
            if method not in self._handlers:
                raise AttributeError("no method {!r}; available: {}".format(method, sorted(self._handlers)))
            result = self._handlers[method](*args, **kwargs)
            return {"id": request_id, "ok": True, "result": result}
        except BaseException as exc:  # report everything to the client, then carry on
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                self._running = False
            return {
                "id": request_id,
                "ok": False,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
