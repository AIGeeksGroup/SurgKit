"""Where each backend lives on this machine.

The simulators and frameworks SurgKit wraps cannot share one Python
environment (they pin different Python, PyTorch and Isaac Sim versions), so a
user tells SurgKit once where each one is installed::

    # ~/.config/surgkit/config.toml  (or the file named by $SURGKIT_CONFIG)
    [simulators.surrol]
    python = "/opt/conda/envs/surrol/bin/python"   # start a worker with this interpreter

    [simulators.sonogym]
    python = "/opt/conda/envs/sonogym/bin/python"
    env = { OMNI_KIT_ACCEPT_EULA = "YES" }         # extra environment variables
    cwd = "/data/SonoGym"                          # working directory of the worker

    [frameworks.groot-h]
    address = "127.0.0.1:5555"                     # connect to a server that is already running

Environment variables override the file: ``SURGKIT_<NAME>_PYTHON`` and
``SURGKIT_<NAME>_ADDRESS``, where ``<NAME>`` is the backend name in upper case
with every other character replaced by ``_`` (``groot-h`` -> ``GROOT_H``).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class BackendLocation:
    """How to reach one backend; all fields empty means "in this process"."""

    python: Optional[str] = None
    address: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)
    cwd: Optional[str] = None
    #: Seconds to wait for a worker to start; simulators can take minutes.
    startup_timeout: float = 900.0

    @property
    def is_remote(self) -> bool:
        return bool(self.python or self.address)


def config_path() -> Path:
    explicit = os.environ.get("SURGKIT_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join("~", ".config")
    return Path(base).expanduser() / "surgkit" / "config.toml"


def load_toml(path: Path) -> Dict[str, Any]:
    try:
        import tomllib as toml  # Python >= 3.11
    except ImportError:
        try:
            import tomli as toml  # type: ignore[no-redef]
        except ImportError:
            raise ImportError(
                "reading {} needs the 'tomli' package on Python < 3.11 "
                "(pip install tomli)".format(path)
            ) from None
    with open(path, "rb") as handle:
        return toml.load(handle)


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """The parsed config file, or ``{}`` if there is none."""
    path = Path(path) if path is not None else config_path()
    if not path.is_file():
        return {}
    return load_toml(path)


def _env_name(name: str, suffix: str) -> str:
    return "SURGKIT_{}_{}".format(re.sub(r"[^A-Za-z0-9]", "_", name).upper(), suffix)


def backend_location(kind: str, name: str, config: Optional[Dict[str, Any]] = None) -> BackendLocation:
    """Where the backend ``name`` of ``kind`` ("simulators" or "frameworks") is."""
    if config is None:
        config = load_config()
    section = dict(config.get(kind, {}).get(name, {}))
    python = os.environ.get(_env_name(name, "PYTHON")) or section.get("python")
    address = os.environ.get(_env_name(name, "ADDRESS")) or section.get("address")
    env = {str(k): str(v) for k, v in dict(section.get("env", {})).items()}
    cwd = section.get("cwd")
    timeout = float(section.get("startup_timeout", 900.0))
    return BackendLocation(
        python=os.path.expanduser(python) if python else None,
        address=address or None,
        env=env,
        cwd=os.path.expanduser(cwd) if cwd else None,
        startup_timeout=timeout,
    )
