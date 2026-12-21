"""Where simulators and frameworks are declared.

An entry stores only strings: a description, the import names that tell
whether the backend is installed, and ``"module:attribute"`` of the adapter
class.  Nothing heavy is imported until a backend is used.

Third-party packages can add entries in two ways: call
:func:`register_simulator` / :func:`register_framework`, or declare a Python
entry point in the group ``surgkit.simulators`` / ``surgkit.frameworks`` whose
value is a function returning an entry.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .errors import BackendNotAvailable, UnknownIdError


@dataclass(frozen=True)
class SimulatorEntry:
    name: str
    title: str
    summary: str
    entry_point: str
    #: Import names; the backend is considered installed if all can be found.
    #: An item may list alternatives separated by ``|``.
    requires: Tuple[str, ...] = ()
    homepage: str = ""
    install: str = ""


@dataclass(frozen=True)
class FrameworkEntry:
    name: str
    title: str
    summary: str
    role: str
    entry_point: str
    requires: Tuple[str, ...] = ()
    homepage: str = ""
    install: str = ""
    #: Programs the adapter runs; each must be on the PATH, or be named by
    #: ``$SURGKIT_<PROGRAM>_BIN``.
    executables: Tuple[str, ...] = ()


_SIMULATORS: Dict[str, SimulatorEntry] = {}
_FRAMEWORKS: Dict[str, FrameworkEntry] = {}
_BACKENDS: Dict[str, Any] = {}
_plugins_loaded = False


def register_simulator(entry: SimulatorEntry, *, replace: bool = False) -> None:
    if entry.name in _SIMULATORS and not replace:
        raise ValueError("a simulator named {!r} is already registered".format(entry.name))
    if "/" in entry.name:
        raise ValueError("a simulator name must not contain '/'")
    _SIMULATORS[entry.name] = entry
    _BACKENDS.pop(entry.name, None)


def register_framework(entry: FrameworkEntry, *, replace: bool = False) -> None:
    from .frameworks.base import ROLES

    if entry.name in _FRAMEWORKS and not replace:
        raise ValueError("a framework named {!r} is already registered".format(entry.name))
    if entry.role not in ROLES:
        raise ValueError("role must be one of {}, got {!r}".format(ROLES, entry.role))
    _FRAMEWORKS[entry.name] = entry


def _load_plugins() -> None:
    """Pick up entries that installed packages declare through entry points."""
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True
    try:
        from importlib import metadata
    except ImportError:  # pragma: no cover - Python < 3.8
        return
    for group, register in (
        ("surgkit.simulators", register_simulator),
        ("surgkit.frameworks", register_framework),
    ):
        try:
            found = metadata.entry_points()
            points = found.select(group=group) if hasattr(found, "select") else found.get(group, [])
        except Exception:  # pragma: no cover - broken metadata in a foreign environment
            continue
        for point in points:
            try:
                register(point.load()(), replace=True)
            except Exception as exc:  # a broken plugin must not break SurgKit
                import warnings

                warnings.warn("could not load SurgKit plugin {!r}: {}".format(point.name, exc))


def simulator_entries() -> List[SimulatorEntry]:
    _load_plugins()
    return list(_SIMULATORS.values())


def framework_entries() -> List[FrameworkEntry]:
    _load_plugins()
    return list(_FRAMEWORKS.values())


def simulator_entry(name: str) -> SimulatorEntry:
    _load_plugins()
    try:
        return _SIMULATORS[name]
    except KeyError:
        raise UnknownIdError(
            "unknown simulator {!r}; known simulators: {}".format(name, ", ".join(sorted(_SIMULATORS)))
        ) from None


def framework_entry(name: str) -> FrameworkEntry:
    _load_plugins()
    try:
        return _FRAMEWORKS[name]
    except KeyError:
        raise UnknownIdError(
            "unknown framework {!r}; known frameworks: {}".format(name, ", ".join(sorted(_FRAMEWORKS)))
        ) from None


def split_env_id(env_id: str) -> Tuple[str, str]:
    """Split ``"simulator/task"``; the task itself may contain slashes."""
    if "/" not in env_id:
        raise UnknownIdError(
            "an environment id has the form 'simulator/task', got {!r}".format(env_id)
        )
    simulator, task = env_id.split("/", 1)
    if not simulator or not task:
        raise UnknownIdError(
            "an environment id has the form 'simulator/task', got {!r}".format(env_id)
        )
    return simulator, task


def resolve(entry_point: str) -> Any:
    """Import ``"package.module:attribute"`` and return the attribute."""
    module_name, _, attribute = entry_point.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, attribute)


def missing_imports(requires: Tuple[str, ...]) -> List[str]:
    """The items of ``requires`` that cannot be found, without importing them."""
    missing = []
    for item in requires:
        if not any(_findable(name) for name in item.split("|")):
            missing.append(item)
    return missing


def _findable(name: str) -> bool:
    if name in sys.modules:
        return True  # already imported (find_spec raises for modules without a spec)
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        # find_spec("a.b") imports "a"; a missing or half-installed parent
        # package means the module is not usable.
        return False


def availability(entry: Any) -> Tuple[bool, str]:
    """Whether a backend can be used in this interpreter, and if not, why."""
    missing = missing_imports(entry.requires)
    if missing:
        return False, "cannot import " + ", ".join(m.replace("|", " or ") for m in missing)
    absent = [name for name in getattr(entry, "executables", ()) if not _program(name)]
    if absent:
        return False, "cannot find the program " + ", ".join(absent)
    return True, ""


def _program(name: str) -> Optional[str]:
    """Path of an external program: ``$SURGKIT_<NAME>_BIN`` if set, else from the PATH."""
    import os
    import shutil

    override = os.environ.get("SURGKIT_{}_BIN".format(name.upper().replace("-", "_")))
    return shutil.which(os.path.expanduser(override)) if override else shutil.which(name)


def simulator_backend(name: str) -> Any:
    """The adapter object for a simulator, created on first use."""
    if name not in _BACKENDS:
        entry = simulator_entry(name)
        _BACKENDS[name] = resolve(entry.entry_point)()
    return _BACKENDS[name]


def require_available(entry: Any) -> None:
    ok, reason = availability(entry)
    if not ok:
        raise BackendNotAvailable(entry.title, reason, _hint(entry))


def _hint(entry: Any) -> str:
    kind = "simulators" if isinstance(entry, SimulatorEntry) else "frameworks"
    lines = []
    if entry.install:
        lines.append("Install: " + entry.install)
    lines.append(
        "If it is installed in another environment, point SurgKit at that interpreter "
        "with [{kind}.{name}] python = \"...\" in the config file "
        "(see `surgkit doctor`), or pass python=... to the call.".format(kind=kind, name=entry.name)
    )
    return "\n".join(lines)


def _clear_backend_cache(name: Optional[str] = None) -> None:
    """Testing helper."""
    if name is None:
        _BACKENDS.clear()
    else:
        _BACKENDS.pop(name, None)
