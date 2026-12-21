"""The two functions most programs need: :func:`make` and :func:`load`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import config as _config
from . import registry
from .errors import SurgKitError
from .frameworks.base import Framework
from .simulators.base import SurgEnv, TaskInfo


def make(
    env_id: str,
    *,
    where: str = "auto",
    python: Optional[str] = None,
    address: Optional[str] = None,
    **kwargs: Any,
) -> SurgEnv:
    """Create an environment from an id of the form ``"simulator/task"``.

    By default (``where="auto"``) SurgKit looks up where the simulator lives:
    an ``address`` or ``python`` given here or in the config file means the
    environment runs in a worker process and a proxy is returned; otherwise it
    is created in this process.  ``where="local"`` forces this process.

    Remaining keyword arguments go to the simulator adapter; see the adapter's
    ``make`` for what it accepts.

    >>> env = surgkit.make("toy/Reach-v0")
    >>> obs, info = env.reset(seed=0)
    """
    simulator, task = registry.split_env_id(env_id)
    entry = registry.simulator_entry(simulator)
    location = _resolve_location("simulators", simulator, where, python, address)
    if location.address:
        from .remote.client import Connection, RemoteEnv

        if kwargs:
            raise SurgKitError(
                "keyword arguments cannot be passed to an environment that is already "
                "running at {}; give them to `surgkit serve` instead".format(location.address)
            )
        return RemoteEnv(Connection(location.address))
    if location.python:
        from .remote.client import Connection, RemoteEnv
        from .remote.launcher import start_worker

        worker, addr, token = start_worker(
            location.python,
            "simulator",
            env_id,
            kwargs,
            env=location.env,
            cwd=location.cwd,
            timeout=location.startup_timeout,
        )
        try:
            return RemoteEnv(Connection(addr, token=token), process=worker)
        except BaseException:
            worker.kill()
            raise
    registry.require_available(entry)
    return registry.simulator_backend(simulator).make(task, **kwargs)


def load(
    name: str,
    *,
    where: str = "auto",
    python: Optional[str] = None,
    address: Optional[str] = None,
    **kwargs: Any,
) -> Framework:
    """Create a framework adapter by name (``"groot-h"``, ``"monai"``, ...).

    ``name`` may also be the Hugging Face id of a catalogued model
    (``"nvidia/NV-Segment-CT"``; see :mod:`surgkit.models`): the adapter that
    runs it is then loaded with that checkpoint.

    The location rules are those of :func:`make`.  The object returned
    implements the interface of the framework's role; see
    :mod:`surgkit.frameworks.base`.
    """
    from . import models as _models

    name, kwargs = _models.resolve_load(name, kwargs)
    entry = registry.framework_entry(name)
    location = _resolve_location("frameworks", name, where, python, address)
    if location.address or location.python:
        from .remote.client import REMOTE_FRAMEWORKS, Connection
        from .remote.launcher import start_worker

        proxy_class = REMOTE_FRAMEWORKS[entry.role]
        if location.address:
            if kwargs:
                raise SurgKitError(
                    "keyword arguments cannot be passed to a framework that is already "
                    "running at {}; give them to `surgkit serve` instead".format(location.address)
                )
            return proxy_class(Connection(location.address))
        worker, addr, token = start_worker(
            location.python,
            "framework",
            name,
            kwargs,
            env=location.env,
            cwd=location.cwd,
            timeout=location.startup_timeout,
        )
        try:
            return proxy_class(Connection(addr, token=token), process=worker)
        except BaseException:
            worker.kill()
            raise
    registry.require_available(entry)
    framework = registry.resolve(entry.entry_point)(**kwargs)
    framework.name = name
    return framework


def _resolve_location(
    kind: str, name: str, where: str, python: Optional[str], address: Optional[str]
) -> _config.BackendLocation:
    if where not in ("auto", "local"):
        raise ValueError("where must be 'auto' or 'local', got {!r}".format(where))
    if address and python:
        raise ValueError("give either address or python, not both")
    if where == "local":
        if address or python:
            raise ValueError("where='local' cannot be combined with address or python")
        return _config.BackendLocation()
    configured = _config.backend_location(kind, name)
    if address:
        return _config.BackendLocation(address=address)
    if python:
        return _config.BackendLocation(
            python=python,
            env=configured.env,
            cwd=configured.cwd,
            startup_timeout=configured.startup_timeout,
        )
    if configured.address:
        return configured
    if configured.python:
        from .remote.launcher import same_interpreter

        if same_interpreter(configured.python):
            return _config.BackendLocation()  # we *are* that environment
        return configured
    return _config.BackendLocation()


def list_simulators() -> List[Dict[str, Any]]:
    """One dict per registered simulator, with whether it is usable here."""
    return [_describe("simulators", e) for e in registry.simulator_entries()]


def list_frameworks() -> List[Dict[str, Any]]:
    """One dict per registered framework, with its role and whether it is usable here."""
    out = []
    for entry in registry.framework_entries():
        item = _describe("frameworks", entry)
        item["role"] = entry.role
        out.append(item)
    return out


def _describe(kind: str, entry: Any) -> Dict[str, Any]:
    ok, reason = registry.availability(entry)
    location = _config.backend_location(kind, entry.name)
    if location.address:
        status = "remote (server at {})".format(location.address)
    elif location.python:
        status = "remote (worker: {})".format(location.python)
    elif ok:
        status = "local"
        # A requirement written "model|client" is met by either package.  If
        # only the client side is here, say so: the adapter can reach a server
        # that someone runs, but cannot load the model in this environment.
        primaries = [item.split("|")[0] for item in entry.requires if "|" in item]
        if kind == "frameworks" and primaries and not all(registry._findable(p) for p in primaries):
            status = "local (client only; needs a running server)"
    else:
        status = "not installed"
    return {
        "name": entry.name,
        "title": entry.title,
        "summary": entry.summary,
        "homepage": entry.homepage,
        "install": entry.install,
        "available": ok or location.is_remote,
        "status": status,
        "reason": "" if ok else reason,
    }


def list_models(**filters: Any) -> List[Dict[str, Any]]:
    """One dict per catalogued model; see :func:`surgkit.models.catalog` for the filters.

    Besides the catalogue fields each dict says whether the weights are on
    this machine (``local``) and how its adapter is reached (``adapter``).
    """
    from . import models as _models

    reach = {item["name"]: item["status"] for item in list_frameworks()}
    out = []
    for entry in _models.catalog(**filters):
        item = entry.to_dict()
        item["local"] = _models.local_path(entry.id)
        item["adapter"] = reach.get(entry.framework, "") if entry.framework else ""
        out.append(item)
    return out


def list_tasks(simulator: Optional[str] = None) -> List[TaskInfo]:
    """The task catalogue, with ids in the ``"simulator/task"`` form.

    The catalogue is static and does not need the simulators installed.
    """
    names = [simulator] if simulator else [e.name for e in registry.simulator_entries()]
    tasks = []
    for name in names:
        registry.simulator_entry(name)  # raises for unknown names
        for info in registry.simulator_backend(name).tasks():
            tasks.append(
                TaskInfo(
                    id="{}/{}".format(name, info.id),
                    robot=info.robot,
                    description=info.description,
                    cameras=info.cameras,
                    oracle=info.oracle,
                )
            )
    return tasks
