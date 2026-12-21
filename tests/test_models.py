"""The model catalogue, loading by model id, and the commands around it."""

import json
import sys
import types

import pytest

import surgkit
from surgkit import models, registry
from surgkit.cli import main
from surgkit.errors import SurgKitError, UnknownIdError

OFFICIAL = {
    "GR00T-H",
    "GR00T-H-N1.7",
    "Cosmos-H-Surgical-Simulator",
    "Cosmos-H-Dreams",
    "Cosmos3-H-Dreams",
    "Cosmos3-H-Embodied-Nano",
    "Cosmos-H-Surgical",
    "Cosmos-Tokenizer-Surg",
    "NV-Reason-CT",
    "NV-Reason-CXR-3B",
    "NV-Segment-CT",
    "NV-Segment-CTMR",
    "NV-Generate-CT",
    "NV-Generate-MR",
    "NV-Generate-MR-Brain",
    "NV-Raw2insights-MRI",
    "NV-Raw2Insights-US",
}


def test_the_catalogue_covers_every_official_model_once():
    names = [m.name for m in models.MODELS]
    assert set(names) == OFFICIAL and len(names) == len(OFFICIAL)
    assert all(m.id.startswith("nvidia/") for m in models.MODELS)


def test_every_entry_is_complete_and_honest_about_its_support():
    frameworks = {e.name: e for e in registry.framework_entries()}
    for m in models.MODELS:
        assert m.status in models.STATUSES
        assert m.task and m.summary and m.license and m.notes, m.id
        assert m.size_gb > 0, m.id
        if m.status == "upstream":
            assert not m.framework, m.id
        else:
            assert m.framework in frameworks, m.id
        # "verified" is a claim about released weights; it must not be made for
        # models whose licence kept them off the development machine.
        if m.status == "verified":
            assert m.commercial is True, m.id


def test_the_models_trained_on_open_h_are_marked():
    assert {m.name for m in models.catalog(open_h=True)} == {
        "GR00T-H",
        "GR00T-H-N1.7",
        "Cosmos-H-Surgical-Simulator",
        "Cosmos-H-Dreams",
        "Cosmos3-H-Dreams",
        "Cosmos3-H-Embodied-Nano",
    }


def test_catalog_filters():
    assert {m.name for m in models.catalog(task="segmentation")} == {"NV-Segment-CT", "NV-Segment-CTMR"}
    assert all(m.status == "verified" for m in models.catalog(status="verified"))
    assert models.catalog(status="verified")
    with pytest.raises(ValueError, match="status"):
        models.catalog(status="works")


def test_find_accepts_the_id_or_the_bare_name_in_any_case():
    entry = models.entry("nvidia/NV-Segment-CT")
    assert models.find("nv-segment-ct") is entry and models.find(" NVIDIA/nv-segment-ct/ ") is entry
    assert models.find("monai") is None
    with pytest.raises(UnknownIdError, match="known models"):
        models.entry("nvidia/NoSuchModel")


def test_a_model_id_resolves_to_its_adapter_and_the_caller_can_override():
    assert models.resolve_load("nvidia/NV-Segment-CTMR", {"device": "cpu"}) == (
        "nv-segment",
        {"model": "nvidia/NV-Segment-CTMR", "device": "cpu"},
    )
    assert models.resolve_load("nvidia/NV-Segment-CT", {"model": "/my/copy"})[1] == {"model": "/my/copy"}
    assert models.resolve_load("monai", {"bundle": "x"}) == ("monai", {"bundle": "x"})


def test_loading_a_model_without_an_adapter_says_where_to_go():
    with pytest.raises(SurgKitError) as error:
        surgkit.load("nvidia/Cosmos3-H-Dreams")
    message = str(error.value)
    assert "no adapter" in message and "github.com/isaac-for-healthcare/Cosmos3-H-Dreams" in message
    with pytest.raises(SurgKitError, match="no code repository is published"):
        surgkit.load("nvidia/NV-Raw2Insights-US")


def test_loading_by_model_id_reaches_the_adapter_with_the_checkpoint(monkeypatch):
    seen = {}

    class Fake(surgkit.Perception):
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def predict(self, image, **kwargs):
            return {}

    monkeypatch.setattr(registry, "resolve", lambda entry_point: Fake)
    monkeypatch.setattr(registry, "require_available", lambda entry: None)
    loaded = surgkit.load("NV-Segment-CT", device="cpu")
    assert seen == {"model": "nvidia/NV-Segment-CT", "device": "cpu"}
    assert loaded.name == "nv-segment"


def test_models_root_comes_from_the_environment_then_the_config(tmp_path, monkeypatch):
    monkeypatch.delenv("SURGKIT_MODELS", raising=False)
    assert models.models_root().endswith("surgkit/models")
    config = tmp_path / "config.toml"
    config.write_text('[models]\nroot = "{}"\n'.format(tmp_path / "from-config"))
    monkeypatch.setenv("SURGKIT_CONFIG", str(config))
    assert models.models_root() == str(tmp_path / "from-config")
    monkeypatch.setenv("SURGKIT_MODELS", str(tmp_path / "from-env"))
    assert models.models_root() == str(tmp_path / "from-env")


def test_local_path_finds_a_directory_or_a_model_under_the_root(tmp_path, monkeypatch):
    monkeypatch.setenv("SURGKIT_MODELS", str(tmp_path))
    assert models.local_path("nvidia/NV-Segment-CT") is None
    (tmp_path / "NV-Segment-CT").mkdir()
    assert models.local_path("nvidia/NV-Segment-CT") is None  # an empty directory is not a download
    (tmp_path / "NV-Segment-CT" / "config.json").write_text("{}")
    assert models.local_path("nvidia/NV-Segment-CT") == str(tmp_path / "NV-Segment-CT")
    assert models.local_path("nv-segment-ct") == str(tmp_path / "NV-Segment-CT")
    assert models.local_path(str(tmp_path)) == str(tmp_path)
    assert models.ensure_local(str(tmp_path)) == str(tmp_path)
    with pytest.raises(SurgKitError, match="neither a directory nor a known model"):
        models.ensure_local("no-such-thing")


@pytest.fixture
def fake_hub(monkeypatch):
    calls = []

    def snapshot_download(repo_id, local_dir=None, allow_patterns=None):
        calls.append({"repo_id": repo_id, "local_dir": local_dir, "allow_patterns": allow_patterns})
        return local_dir

    module = types.ModuleType("huggingface_hub")
    module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return calls


def test_download_states_the_licence_and_fetches_into_the_models_root(tmp_path, monkeypatch, fake_hub):
    monkeypatch.setenv("SURGKIT_MODELS", str(tmp_path))
    lines = []
    path = models.download("NV-Segment-CTMR", patterns=["*.json"], log=lines.append)
    assert path == str(tmp_path / "NV-Segment-CTMR")
    assert fake_hub == [
        {"repo_id": "nvidia/NV-Segment-CTMR", "local_dir": path, "allow_patterns": ["*.json"]}
    ]
    assert "NON-COMMERCIAL" in lines[0] and "1.7 GB" in lines[0]
    lines.clear()
    models.download("nvidia/NV-Segment-CT", root=str(tmp_path / "elsewhere"), log=lines.append)
    assert "commercial use permitted" in lines[0]
    assert fake_hub[-1]["local_dir"] == str(tmp_path / "elsewhere" / "NV-Segment-CT")


def test_download_takes_any_repository_id_but_not_a_bare_unknown_name(tmp_path, fake_hub):
    models.download("someone/some-model", root=str(tmp_path))
    assert fake_hub[-1]["repo_id"] == "someone/some-model"
    with pytest.raises(SurgKitError, match="not a catalogued model"):
        models.download("some-model", root=str(tmp_path))


def test_list_models_adds_where_the_weights_and_the_adapter_are(tmp_path, monkeypatch):
    monkeypatch.setenv("SURGKIT_MODELS", str(tmp_path))
    (tmp_path / "NV-Reason-CT").mkdir()
    (tmp_path / "NV-Reason-CT" / "config.json").write_text("{}")
    listed = {m["name"]: m for m in surgkit.list_models()}
    assert listed["NV-Reason-CT"]["local"] == str(tmp_path / "NV-Reason-CT")
    assert listed["NV-Segment-CT"]["local"] is None
    assert listed["Cosmos-H-Dreams"]["adapter"] == ""
    assert listed["NV-Reason-CT"]["adapter"]  # "not installed", "local" or a worker
    assert listed["NV-Reason-CT"]["url"] == "https://huggingface.co/nvidia/NV-Reason-CT"


# -- commands -------------------------------------------------------------------


def test_cli_lists_models_with_their_support_level(capsys):
    assert main(["list", "models"]) == 0
    out = capsys.readouterr().out
    assert "nvidia/NV-Segment-CT" in out and "verified" in out and "upstream" in out
    assert out.count("nvidia/") == len(models.MODELS)
    assert main(["list", "models", "--status", "upstream", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed and all(m["status"] == "upstream" for m in listed)


def test_cli_model_shows_licence_and_how_to_get_it(capsys):
    assert main(["model", "nv-reason-cxr-3b"]) == 0
    out = capsys.readouterr().out
    assert "commercial use NOT permitted" in out and "surgkit download nvidia/NV-Reason-CXR-3B" in out
    assert main(["model", "nope"]) == 1
    assert "unknown model" in capsys.readouterr().err


def test_cli_download(tmp_path, capsys, fake_hub):
    assert main(["download", "nvidia/Cosmos-Tokenizer-Surg", "--root", str(tmp_path), "--include", "540p/*"]) == 0
    assert fake_hub[0]["allow_patterns"] == ["540p/*"]
    out = capsys.readouterr().out
    assert "licence: NVIDIA Open Model License" in out and str(tmp_path / "Cosmos-Tokenizer-Surg") in out


def test_install_hints_point_at_sections_that_exist():
    """`surgkit doctor` sends people to the docs; the places it names must be there."""
    import os
    import re

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    entries = list(registry.simulator_entries()) + list(registry.framework_entries())
    checked = 0
    for entry in entries:
        for path, anchor in re.findall(r"(docs/\w+\.md)#([\w-]+)", entry.install):
            headings = {
                re.sub(r"[^\w\- ]", "", line.lstrip("#").strip().lower()).replace(" ", "-")
                for line in open(os.path.join(root, path))
                if line.startswith("#")
            }
            assert anchor in headings, "{}: {}#{}".format(entry.name, path, anchor)
            checked += 1
    assert checked >= 10
