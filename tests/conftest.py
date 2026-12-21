"""Shared fixtures.

Tests marked ``@pytest.mark.backend("name")`` need a real simulator or
framework.  They run when SurgKit can reach it (installed here, or located by
``SURGKIT_<NAME>_PYTHON`` / the config file) and are skipped otherwise, so the
default test run needs nothing but NumPy.
"""

import os
import sys

import pytest

import surgkit


@pytest.fixture(autouse=True)
def _isolated_config(request, tmp_path, monkeypatch):
    """Tests must not depend on the developer's own config file or environment.

    Only tests marked ``backend`` see the ``SURGKIT_<NAME>_PYTHON`` /
    ``SURGKIT_<NAME>_ADDRESS`` variables that locate real backends.
    """
    if os.environ.get("SURGKIT_TEST_USE_REAL_CONFIG"):
        return
    monkeypatch.setenv("SURGKIT_CONFIG", str(tmp_path / "no-such-config.toml"))
    if request.node.get_closest_marker("backend") is None:
        for key in list(os.environ):
            if key.startswith("SURGKIT_") and key.endswith(("_PYTHON", "_ADDRESS")):
                monkeypatch.delenv(key)


def _reachable(name):
    for kind, items in (("simulators", surgkit.list_simulators()), ("frameworks", surgkit.list_frameworks())):
        for item in items:
            if item["name"] == name:
                return item["available"]
    return False


def pytest_collection_modifyitems(config, items):
    for item in items:
        marker = item.get_closest_marker("backend")
        if marker is None:
            continue
        name = marker.args[0]
        if not _reachable(name):
            item.add_marker(
                pytest.mark.skip(
                    reason="backend {!r} is not reachable; set SURGKIT_{}_PYTHON".format(
                        name, name.upper().replace("-", "_")
                    )
                )
            )


@pytest.fixture
def toy_env():
    env = surgkit.make("toy/Reach-v0")
    yield env
    env.close()


@pytest.fixture
def python_exe():
    return sys.executable
