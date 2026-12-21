"""Open-H-Embodiment: find, fetch and load its sub-datasets.

`Open-H <https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment>`_
is one Hugging Face repository holding 165 separate LeRobot v2.1 datasets
(surgical robots, robotic ultrasound, endoscopy; about 123,000 episodes and
770 hours from 24 institutions; CC-BY-4.0).  It is several terabytes, and the
sub-datasets differ in cameras, state and action layout, so this module
provides what is needed to work with it selectively:

* :func:`catalog` and :func:`find` list the sub-datasets with their robot,
  cameras, action features and size, from a snapshot shipped with SurgKit
  (no download);
* :func:`download` fetches the metadata and chosen episodes of one
  sub-dataset, a few megabytes instead of the whole repository;
* :func:`load` opens a downloaded sub-dataset as a :class:`surgkit.data.Dataset`.

Three sub-datasets declare no LeRobot version and cannot be read
(``catalog()`` marks them ``readable: False``).  Eight readable ones have no
feature named ``action``: seven split the action over several features, one
has a single ``action.label``.  :func:`load` uses all of a sub-dataset's
action features, concatenated, unless you name the ones you want.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from . import data
from .errors import SurgKitError

REPO_ID = "nvidia/PhysicalAI-Robotics-Open-H-Embodiment"
_CATALOG: Optional[Dict[str, Any]] = None


def _snapshot() -> Dict[str, Any]:
    global _CATALOG
    if _CATALOG is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "open_h_catalog.json")
        with open(path) as handle:
            _CATALOG = json.load(handle)
    return _CATALOG


def catalog() -> List[Dict[str, Any]]:
    """One entry per sub-dataset, as its metadata declared it on the snapshot date."""
    out = []
    for entry in _snapshot()["subdatasets"]:
        item = copy.deepcopy(entry)
        item["readable"] = str(entry.get("lerobot_version") or "").startswith("v2")
        fps = entry.get("fps") or 0
        item["hours"] = round((entry.get("frames") or 0) / fps / 3600.0, 2) if fps else None
        out.append(item)
    return out


def snapshot_date() -> str:
    return str(_snapshot().get("snapshot", ""))


def find(query: str = "", *, category: Optional[str] = None, robot: Optional[str] = None) -> List[Dict[str, Any]]:
    """Sub-datasets whose path contains ``query`` (case-insensitive), optionally filtered.

    ``category`` is ``"Surgical"``, ``"Ultrasound"`` or ``"Endoscopy"``;
    ``robot`` matches the declared ``robot_type`` as a substring.
    """
    needle = query.lower()
    out = []
    for entry in catalog():
        if needle and needle not in entry["path"].lower():
            continue
        if category and entry["category"].lower() != category.lower():
            continue
        if robot and robot.lower() not in str(entry.get("robot_type") or "").lower():
            continue
        out.append(entry)
    return out


def entry(path: str) -> Dict[str, Any]:
    """The catalogue entry of one sub-dataset, by its path inside the repository."""
    wanted = path.strip("/")
    for item in catalog():
        if item["path"] == wanted:
            return item
    close = [e["path"] for e in find(wanted.split("/")[-1])][:5]
    raise SurgKitError(
        "Open-H has no sub-dataset {!r}{}".format(
            path, "; did you mean: {}".format(", ".join(close)) if close else "; see open_h.catalog()"
        )
    )


def episode_files(path: str, episodes: Sequence[int]) -> List[str]:
    """Repository paths of the files that hold ``episodes`` of one sub-dataset."""
    item = entry(path)
    if not item["readable"]:
        raise SurgKitError("{} declares no LeRobot version; its layout is unknown".format(path))
    chunk = int(item.get("chunks_size") or 1000)
    files = []
    for index in episodes:
        place = {"episode_chunk": int(index) // chunk, "episode_index": int(index)}
        files.append("{}/{}".format(item["path"], item["data_path"].format(**place)))
        for camera in item["cameras"]:
            files.append("{}/{}".format(item["path"], item["video_path"].format(video_key=camera, **place)))
    return files


def download(
    path: str,
    dest: str,
    *,
    episodes: Union[int, Sequence[int]] = 1,
    cameras: Optional[Sequence[str]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> str:
    """Fetch the metadata and some episodes of one sub-dataset; return its local directory.

    ``episodes`` is a count (the first so many) or a list of episode indices.
    ``cameras`` limits the videos to those features (full names, such as
    ``observation.images.endoscope.left``).  Files already present are not
    downloaded again.  Needs ``huggingface_hub`` (``pip install surgkit[data]``).
    """
    try:
        from huggingface_hub import hf_hub_download, list_repo_tree
    except ImportError:
        raise SurgKitError("downloading Open-H needs huggingface_hub: pip install surgkit[data]") from None
    item = entry(path)
    wanted = list(range(int(episodes))) if isinstance(episodes, int) else [int(i) for i in episodes]
    total = int(item.get("episodes") or 0)
    if any(i < 0 for i in wanted):
        raise SurgKitError("episode indices start at 0; got {}".format(min(wanted)))
    beyond = [i for i in wanted if total and i >= total]
    if beyond:
        raise SurgKitError("{} has {} episodes; there is no episode {}".format(path, total, beyond[0]))
    files = [
        "{}/meta/{}".format(item["path"], node.path.split("/")[-1])
        for node in list_repo_tree(REPO_ID, path_in_repo=item["path"] + "/meta", repo_type="dataset")
        if type(node).__name__ == "RepoFile"
    ]
    for name in episode_files(path, wanted):
        if cameras is not None and name.endswith(".mp4") and not any(
            "/{}/".format(c) in name or name.endswith("/{}.mp4".format(c)) for c in cameras
        ):
            continue
        files.append(name)
    dest = os.path.expanduser(dest)
    for name in files:
        if not os.path.exists(os.path.join(dest, name)):
            if log:
                log("fetching {}".format(name))
            hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=dest)
    return os.path.join(dest, item["path"])


def load(
    path: str,
    root: str,
    *,
    action: Union[str, Sequence[str], None] = None,
    cameras: Optional[Dict[str, str]] = None,
    episodes: Optional[Sequence[int]] = None,
    **kwargs: Any,
) -> data.Dataset:
    """Open a sub-dataset downloaded under ``root`` (the ``dest`` given to :func:`download`).

    By default the dataset contains the episodes that are present on disk.
    ``action`` defaults to the feature ``action``, or to all of the dataset's
    action features where it has no combined one.
    """
    item = entry(path)
    directory = os.path.join(os.path.expanduser(root), item["path"])
    if not os.path.exists(os.path.join(directory, "meta", "info.json")):
        raise SurgKitError(
            "{} is not downloaded under {}; call open_h.download({!r}, {!r}) first".format(path, root, path, root)
        )
    if action is None:
        action = "action" if "action" in item["actions"] else sorted(item["actions"])
    if episodes is None:
        chunk = int(item.get("chunks_size") or 1000)
        episodes = [
            i
            for i in range(int(item.get("episodes") or 0))
            if os.path.exists(
                os.path.join(directory, item["data_path"].format(episode_chunk=i // chunk, episode_index=i))
            )
        ]
        if not episodes:
            raise SurgKitError("no episode of {} is downloaded under {}".format(path, root))
    if cameras is None:
        # Only cameras whose video is present for the first episode: a partial
        # download may have left some out on purpose.
        chunk = int(item.get("chunks_size") or 1000)
        first = {"episode_chunk": episodes[0] // chunk, "episode_index": episodes[0]}
        cameras = {}
        for key in item["cameras"]:
            if os.path.exists(os.path.join(directory, item["video_path"].format(video_key=key, **first))):
                cameras[key.split("observation.images.", 1)[-1].split("observation.", 1)[-1]] = key
    return data.load_lerobot(
        directory,
        action=action,
        cameras=cameras,
        episodes=episodes,
        name="open-h/" + item["path"],
        **kwargs,
    )
