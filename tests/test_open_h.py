import glob
import json
import os
import re
import shutil
import sys
import types
from collections import Counter

import numpy as np
import pytest

import surgkit
from surgkit import open_h
from surgkit.cli import main
from surgkit.eval import evaluate_open_loop, mean_action_policy

TISSUE = "Surgical/hamlyn/tissue_lifting"  # 75 episodes, four cameras, one `action`
PIERCE = "Surgical/jhu/lcsr/miracle/prepare_to_pierce"  # 2 episodes, two cameras, one `action`
COLDCUT = "Surgical/jhu/lcsr/smarts/SurgSync-stitch-coldcut/P3"  # 11 action features, no `action`
LIVER = "Ultrasound/hkbu/ultravision_lab/3Dircadb1.1"  # videos in one folder per episode
UNREADABLE = [
    "Surgical/utenn/benchtop_datasets_round2_with_part_seg",
    "Surgical/utenn/surgical_video_datasets_round2_with_part_seg",
    "Surgical/utenn/surgical_video_datasets_with_tip_pose",
]


# -- the catalogue ------------------------------------------------------------


def test_catalogue_lists_165_subdatasets_in_three_categories():
    entries = open_h.catalog()
    assert len(entries) == 165 and len({e["path"] for e in entries}) == 165
    assert Counter(e["category"] for e in entries) == {
        "Surgical": 84, "Ultrasound": 73, "Endoscopy": 8
    }
    assert all(e["path"].startswith(e["category"] + "/") for e in entries)
    assert len({e["institution"] for e in entries}) == 24
    # The module's own summary: "about 123,000 episodes and 770 hours".
    assert round(sum(e["episodes"] or 0 for e in entries), -3) == 123000
    assert 765 < sum(e["hours"] or 0 for e in entries) < 780
    assert re.match(r"^\d{4}-\d{2}-\d{2}$", open_h.snapshot_date())


def test_three_subdatasets_declare_no_version_and_are_not_readable():
    entries = open_h.catalog()
    unreadable = [e for e in entries if not e["readable"]]
    assert sorted(e["path"] for e in unreadable) == UNREADABLE
    assert all(e["lerobot_version"] is None for e in unreadable)
    assert {e["lerobot_version"] for e in entries if e["readable"]} == {"v2.1"}
    for path in UNREADABLE:
        with pytest.raises(surgkit.SurgKitError, match="declares no LeRobot version"):
            open_h.episode_files(path, [0])


def test_subdatasets_without_a_plain_action_feature():
    entries = open_h.catalog()
    readable = [e for e in entries if e["readable"] and "action" not in e["actions"]]
    assert len(readable) == 8
    # Seven split the action over several features; one has a single feature of another name.
    several = [e["path"] for e in readable if len(e["actions"]) > 1]
    assert len(several) == 7 and all("/SurgSync-" in path for path in several)
    assert [(e["path"], e["actions"]) for e in readable if len(e["actions"]) == 1] == [
        ("Surgical/utenn/surgical_video_datasets", {"action.label": 1})
    ]
    assert all(key.startswith("action.") for e in readable for key in e["actions"])
    # Counting the unreadable ones as well, ten: two of those declare no action at all.
    assert len([e for e in entries if "action" not in e["actions"]]) == 10
    assert [e["path"] for e in entries if not e["actions"]] == [UNREADABLE[0], UNREADABLE[2]]


def test_catalog_adds_readable_and_hours_to_a_copy_of_each_entry():
    item = open_h.entry(TISSUE)
    assert item["readable"] is True and (item["robot_type"], item["fps"]) == ("dvrk", 15)
    assert (item["episodes"], item["frames"]) == (75, 8180)
    assert item["hours"] == 0.15  # 8180 frames at 15 Hz
    assert item["cameras"] == [
        "observation.images." + name for name in ("color", "depth", "wrist_left", "wrist_right")
    ]
    assert item["actions"] == {
        "action": 16, "action.cartesian_absolute": 16, "action.joint_positions": 14
    }
    assert open_h.entry(UNREADABLE[0])["hours"] is None  # no frame rate declared
    item["path"] = "changed"
    item["hours"] = -1
    assert open_h.entry(TISSUE)["hours"] == 0.15  # the caller's copy is its own


def test_find_filters_by_text_category_and_robot():
    assert len(open_h.find()) == 165
    assert [e["path"] for e in open_h.find("TISSUE_LIFTING")] == [TISSUE]
    assert len(open_h.find("surgsync-")) == 7  # the paths say SurgSync: case is ignored
    assert open_h.find("no such thing") == []
    endoscopy = open_h.find(category="endoscopy")
    assert len(endoscopy) == 8 and all(e["path"].startswith("Endoscopy/") for e in endoscopy)
    assert len(open_h.find(category="Ultrasound")) == 73
    dvrk = open_h.find(robot="DVRK")  # a substring of the robot type, in any case
    assert len(dvrk) == 50 and {e["robot_type"] for e in dvrk} == {"dvrk", "dVRK-Si"}
    hamlyn = open_h.find("hamlyn", category="Surgical", robot="dvrk")
    assert len(hamlyn) == 7 and all(e["institution"] == "hamlyn" for e in hamlyn)
    assert open_h.find("hamlyn", category="Ultrasound") == []


def test_entry_looks_up_one_subdataset_and_suggests_near_misses():
    assert open_h.entry("/" + TISSUE + "/")["path"] == TISSUE
    with pytest.raises(surgkit.SurgKitError) as excinfo:
        open_h.entry("Surgical/hamlyn/tissue_lift")
    message = str(excinfo.value)
    assert "no sub-dataset 'Surgical/hamlyn/tissue_lift'" in message
    assert "did you mean: " + TISSUE in message
    with pytest.raises(surgkit.SurgKitError, match=r"'nowhere/at_all'; see open_h.catalog\(\)"):
        open_h.entry("nowhere/at_all")


def test_episode_files_follow_each_subdatasets_own_layout():
    files = open_h.episode_files(TISSUE, [0, 12])
    assert files[:5] == [
        TISSUE + "/data/chunk-000/episode_000000.parquet",
        TISSUE + "/videos/chunk-000/observation.images.color/episode_000000.mp4",
        TISSUE + "/videos/chunk-000/observation.images.depth/episode_000000.mp4",
        TISSUE + "/videos/chunk-000/observation.images.wrist_left/episode_000000.mp4",
        TISSUE + "/videos/chunk-000/observation.images.wrist_right/episode_000000.mp4",
    ]
    assert len(files) == 10 and files[5] == TISSUE + "/data/chunk-000/episode_000012.parquet"
    # Chunks of 100 episodes, in folders called case-NNN.
    assert open_h.entry(COLDCUT)["chunks_size"] == 100
    assert open_h.episode_files(COLDCUT, [150]) == [
        COLDCUT + "/data/case-001/episode_000150.parquet",
        COLDCUT + "/videos/case-001/observation.images.camera_side_view/episode_000150.mp4",
        COLDCUT + "/videos/case-001/observation.images.endoscope_left/episode_000150.mp4",
        COLDCUT + "/videos/case-001/observation.images.endoscope_right/episode_000150.mp4",
    ]
    # One video folder per episode instead of one per camera.
    assert open_h.episode_files(LIVER, [3]) == [
        LIVER + "/data/chunk-000/episode_000003.parquet",
        LIVER + "/videos/episode_000003/observation.images.ultrasound.mp4",
    ]
    # No chunk size declared: LeRobot's default of 1000.
    simulation = (
        "Surgical/stanford/collaborative_haptics_and_robotics_in_medicine_lab/simulation/"
        "block_transfer_sim_lerobot_1_28"
    )
    assert open_h.entry(simulation)["chunks_size"] is None
    assert open_h.episode_files(simulation, [499])[0].endswith("/chunk-000/episode_000499.parquet")
    assert open_h.episode_files(TISSUE, []) == []
    with pytest.raises(surgkit.SurgKitError, match="no sub-dataset"):
        open_h.episode_files("Surgical/nobody/nothing", [0])


# -- download, against a stand-in for huggingface_hub -------------------------


class RepoFile:
    def __init__(self, path):
        self.path = path


class RepoFolder(RepoFile):
    pass


class FakeHub:
    """Stands in for the ``huggingface_hub`` module, so that nothing leaves the machine.

    Every sub-dataset's meta folder holds the files named in ``meta``, and one folder.
    A download creates the file under ``local_dir``: a copy of the file of that name
    under ``source`` if there is one, an empty file otherwise.  ``fetched`` records
    what was asked for.
    """

    def __init__(self):
        self.meta = ["info.json", "episodes.jsonl", "tasks.jsonl"]
        self.source = None
        self.listed = []
        self.fetched = []

    def list_repo_tree(self, repo_id, path_in_repo=None, repo_type=None):
        assert (repo_id, repo_type) == (open_h.REPO_ID, "dataset")
        self.listed.append(path_in_repo)
        files = [RepoFile("{}/{}".format(path_in_repo, name)) for name in self.meta]
        return iter([RepoFolder(path_in_repo + "/archive")] + files)

    def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None):
        assert (repo_id, repo_type) == (open_h.REPO_ID, "dataset")
        self.fetched.append(filename)
        target = os.path.join(local_dir, filename)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        origin = os.path.join(self.source, filename) if self.source else ""
        if os.path.exists(origin):
            shutil.copyfile(origin, target)
        else:
            open(target, "w").close()
        return target


@pytest.fixture
def hub(monkeypatch):
    fake = FakeHub()
    module = types.ModuleType("huggingface_hub")
    module.hf_hub_download = fake.hf_hub_download
    module.list_repo_tree = fake.list_repo_tree
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return fake


def meta_files(path):
    names = ("info.json", "episodes.jsonl", "tasks.jsonl")  # what FakeHub lists, in its order
    return ["{}/meta/{}".format(path, name) for name in names]


def test_download_fetches_the_metadata_and_the_first_episodes(hub, tmp_path):
    dest = str(tmp_path / "open-h")
    lines = []
    directory = open_h.download(TISSUE, dest, episodes=2, log=lines.append)
    assert directory == os.path.join(dest, TISSUE)
    assert hub.listed == [TISSUE + "/meta"]
    assert hub.fetched == meta_files(TISSUE) + open_h.episode_files(TISSUE, [0, 1])
    assert len(hub.fetched) == 3 + 2 * (1 + 4)  # per episode: one table, four videos
    assert not [name for name in hub.fetched if "/archive" in name]  # folders are not files
    assert lines == ["fetching " + name for name in hub.fetched]
    assert all(os.path.isfile(os.path.join(dest, name)) for name in hub.fetched)


def test_download_defaults_to_one_episode_and_accepts_indices(hub, tmp_path):
    open_h.download(TISSUE, str(tmp_path / "a"))
    assert hub.fetched == meta_files(TISSUE) + open_h.episode_files(TISSUE, [0])
    del hub.fetched[:]
    open_h.download(TISSUE, str(tmp_path / "b"), episodes=[74, 3])
    assert hub.fetched == meta_files(TISSUE) + open_h.episode_files(TISSUE, [74, 3])
    del hub.fetched[:]
    open_h.download(TISSUE, str(tmp_path / "c"), episodes=0)
    assert hub.fetched == meta_files(TISSUE)  # the metadata alone


def test_download_can_be_limited_to_some_cameras(hub, tmp_path):
    cameras = ["observation.images.color", "observation.images.wrist_left"]
    open_h.download(TISSUE, str(tmp_path / "a"), episodes=2, cameras=cameras)
    videos = [name for name in hub.fetched if name.endswith(".mp4")]
    assert videos == [
        "{}/videos/chunk-000/{}/episode_00000{}.mp4".format(TISSUE, camera, i)
        for i in range(2)
        for camera in cameras
    ]
    tables = [name for name in hub.fetched if name.endswith(".parquet")]
    assert len(tables) == 2 and len(hub.fetched) == 3 + 2 + 4
    del hub.fetched[:]
    # A camera is named in full: `wrist` is neither wrist_left nor wrist_right.
    open_h.download(TISSUE, str(tmp_path / "b"), cameras=["observation.images.wrist", "color"])
    assert hub.fetched == meta_files(TISSUE) + [TISSUE + "/data/chunk-000/episode_000000.parquet"]
    del hub.fetched[:]
    # The same where the camera names the file, not the folder.
    open_h.download(LIVER, str(tmp_path / "c"), cameras=["observation.images.ultrasound"])
    assert hub.fetched[-1] == LIVER + "/videos/episode_000000/observation.images.ultrasound.mp4"
    del hub.fetched[:]
    open_h.download(LIVER, str(tmp_path / "d"), cameras=[])
    assert hub.fetched == meta_files(LIVER) + [LIVER + "/data/chunk-000/episode_000000.parquet"]


def test_download_does_not_fetch_what_is_already_there(hub, tmp_path):
    dest = str(tmp_path / "open-h")
    open_h.download(TISSUE, dest, episodes=2)
    del hub.fetched[:]
    lines = []
    assert open_h.download(TISSUE, dest, episodes=2, log=lines.append) == os.path.join(dest, TISSUE)
    assert hub.fetched == [] and lines == []
    open_h.download(TISSUE, dest, episodes=3)
    assert hub.fetched == open_h.episode_files(TISSUE, [2])  # only what the third episode adds
    del hub.fetched[:]
    os.remove(os.path.join(dest, TISSUE, "meta", "tasks.jsonl"))
    open_h.download(TISSUE, dest, episodes=1)
    assert hub.fetched == [TISSUE + "/meta/tasks.jsonl"]


def test_download_refuses_negative_episode_indices(hub, tmp_path):
    with pytest.raises(surgkit.SurgKitError, match="episode indices start at 0; got -1"):
        open_h.download(TISSUE, str(tmp_path / "a"), episodes=[0, -1])
    assert hub.fetched == []


def test_catalogue_entries_can_be_changed_without_changing_the_catalogue():
    first = open_h.entry(TISSUE)
    first["cameras"].clear()
    first["actions"].clear()
    again = open_h.entry(TISSUE)
    assert again["cameras"] and again["actions"]


def test_download_refuses_episodes_beyond_the_datasets_size(hub, tmp_path):
    dest = str(tmp_path / "open-h")
    assert open_h.entry(TISSUE)["episodes"] == 75
    for episodes in ([75], 76):  # indices, or a count: the last of 76 would be number 75
        with pytest.raises(surgkit.SurgKitError, match="has 75 episodes; there is no episode 75$"):
            open_h.download(TISSUE, dest, episodes=episodes)
    with pytest.raises(surgkit.SurgKitError, match="there is no episode 80$"):
        open_h.download(TISSUE, dest, episodes=[0, 80, 75])
    assert hub.fetched == [] and hub.listed == [] and not os.path.exists(dest)
    open_h.download(TISSUE, dest, episodes=[74])  # the last one
    assert hub.fetched[-5] == TISSUE + "/data/chunk-000/episode_000074.parquet"


def test_download_refuses_unknown_and_unreadable_subdatasets(hub, tmp_path):
    with pytest.raises(surgkit.SurgKitError, match="no sub-dataset"):
        open_h.download("Surgical/nobody/nothing", str(tmp_path))
    with pytest.raises(surgkit.SurgKitError, match="declares no LeRobot version"):
        open_h.download(UNREADABLE[1], str(tmp_path))
    assert hub.fetched == [] and os.listdir(str(tmp_path)) == []


def test_download_says_what_to_install_without_huggingface_hub(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # makes the import fail
    with pytest.raises(surgkit.SurgKitError, match=r"needs huggingface_hub: pip install surgkit"):
        open_h.download(TISSUE, str(tmp_path))


# -- loading what was downloaded ----------------------------------------------


def numbers(item, key, index, length):
    """What the synthetic sub-datasets store for one feature: distinct, exact in float32."""
    widths = dict(item["actions"], **item["states"])
    grid = np.arange(length * widths[key], dtype=np.float32).reshape(length, widths[key])
    return grid / 8.0 + 10.0 * index + 100.0 * sorted(widths).index(key)


def write_subdataset(root, path, episodes, cameras=(), length=6):
    """Write some episodes of one catalogue entry under ``root``, laid out as Open-H has them.

    The numbers are synthetic; the directory, the file names and the features (names and
    widths) are the entry's own.  The metadata describes the whole sub-dataset, as it does
    after a partial download.  Videos are written for ``cameras`` only.
    """
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    item = open_h.entry(path)
    directory = os.path.join(str(root), item["path"])
    features = {}
    for key, width in list(item["actions"].items()) + list(item["states"].items()):
        features[key] = {"dtype": "float32", "shape": [width], "names": None}
    for key in item["cameras"]:
        features[key] = {
            "dtype": "video", "shape": [32, 48, 3], "names": ["height", "width", "channel"]
        }
    info = {
        "codebase_version": item["lerobot_version"],
        "robot_type": item["robot_type"],
        "fps": item["fps"],
        "total_episodes": item["episodes"],
        "total_frames": item["frames"],
        "chunks_size": item["chunks_size"],
        "data_path": item["data_path"],
        "video_path": item["video_path"],
        "features": features,
    }
    os.makedirs(os.path.join(directory, "meta"))
    with open(os.path.join(directory, "meta", "info.json"), "w") as handle:
        json.dump(info, handle)
    with open(os.path.join(directory, "meta", "episodes.jsonl"), "w") as handle:
        for index in range(item["episodes"]):
            record = {"episode_index": index, "tasks": ["pierce the tissue"], "length": length}
            handle.write(json.dumps(record) + "\n")
    with open(os.path.join(directory, "meta", "tasks.jsonl"), "w") as handle:
        handle.write(json.dumps({"task_index": 0, "task": "pierce the tissue"}) + "\n")
    for index in episodes:
        place = {"episode_chunk": index // item["chunks_size"], "episode_index": index}
        table = {}
        for key, feature in features.items():
            if feature["dtype"] != "video":
                values = numbers(item, key, index, length)
                table[key] = pa.array(values.tolist(), type=pa.list_(pa.float32(), values.shape[1]))
        target = os.path.join(directory, item["data_path"].format(**place))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        pq.write_table(pa.table(table), target)
        for key in cameras:
            iio = pytest.importorskip("imageio.v3")
            pytest.importorskip("imageio_ffmpeg")
            target = os.path.join(directory, item["video_path"].format(video_key=key, **place))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            frames = np.full((length, 32, 48, 3), 60 + 40 * index, dtype=np.uint8)
            iio.imwrite(target, frames, plugin="FFMPEG", fps=item["fps"])
    return str(root)


def test_load_opens_the_episodes_that_are_on_disk(tmp_path):
    item = open_h.entry(PIERCE)
    assert item["episodes"] == 2 and item["actions"] == {"action": 14}
    root = write_subdataset(tmp_path, PIERCE, episodes=[1])  # the second of its two episodes
    dataset = open_h.load(PIERCE, root)
    assert dataset.name == "open-h/" + PIERCE and dataset.spec.id == "lerobot/open-h/" + PIERCE
    assert len(dataset) == 1
    episode = dataset[0]
    assert episode.meta == {"episode_index": 1, "length": 6}
    assert episode.instruction == "pierce the tissue"
    assert dataset.spec.action.dim == 14 and dataset.spec.action.fields == ()
    assert np.array_equal(episode.actions, numbers(item, "action", 1, 6))
    assert dataset.spec.robot == "dvrk" and dataset.spec.control_hz == 15.0
    assert {s.description: s.shape for s in dataset.spec.state.values()} == {
        key: (width,) for key, width in item["states"].items()
    }
    assert dataset.spec.images == {}  # no video was downloaded
    surgkit.check_obs(episode.obs(0), dataset.spec)
    both = open_h.load(PIERCE, write_subdataset(tmp_path / "both", PIERCE, episodes=[0, 1]))
    assert [e.meta["episode_index"] for e in both] == [0, 1]


def test_load_uses_only_the_cameras_whose_video_is_there(tmp_path):
    item = open_h.entry(PIERCE)
    assert item["cameras"] == ["observation.images.left", "observation.images.right"]
    root = write_subdataset(tmp_path, PIERCE, episodes=[1], cameras=["observation.images.right"])
    dataset = open_h.load(PIERCE, root)
    assert list(dataset.spec.images) == ["right"]
    assert dataset.spec.images["right"].description == "observation.images.right"
    episode = dataset[0]
    frames = episode.frames("right")
    assert frames.shape == (6, 32, 48, 3) and len(episode) == episode.observations == 6
    assert abs(frames.mean() - 100) < 4  # the video of episode 1
    surgkit.check_obs(episode.obs(5), dataset.spec)
    # Asking for a camera that was not downloaded fails when its frames are needed.
    named = open_h.load(PIERCE, root, cameras={"left": "observation.images.left"})
    assert list(named.spec.images) == ["left"]
    with pytest.raises(surgkit.SurgKitError, match="cannot decode .*observation.images.left"):
        named[0].obs(0)


def test_load_says_what_to_do_when_nothing_is_downloaded(tmp_path):
    root = str(tmp_path)
    with pytest.raises(surgkit.SurgKitError) as excinfo:
        open_h.load(PIERCE, root)
    message = str(excinfo.value)
    assert "{} is not downloaded under {}".format(PIERCE, root) in message
    assert "open_h.download({!r}, {!r})".format(PIERCE, root) in message
    write_subdataset(root, PIERCE, episodes=[])  # the metadata alone
    with pytest.raises(surgkit.SurgKitError, match="no episode of .* is downloaded under"):
        open_h.load(PIERCE, root)
    with pytest.raises(surgkit.SurgKitError, match="no sub-dataset"):
        open_h.load("Surgical/nobody/nothing", root)


def test_load_concatenates_every_action_feature_where_there_is_no_combined_one(tmp_path):
    item = open_h.entry(COLDCUT)
    keys = sorted(item["actions"])
    assert len(keys) == 11 and "action" not in keys
    root = write_subdataset(tmp_path, COLDCUT, episodes=[0, 103], length=4)
    assert os.path.exists(os.path.join(root, COLDCUT, "data", "case-001", "episode_000103.parquet"))
    dataset = open_h.load(COLDCUT, root)
    assert [e.meta["episode_index"] for e in dataset] == [0, 103]
    action = dataset.spec.action
    assert action.field_names == keys and action.dim == sum(item["actions"].values()) == 50
    recorded = dataset[1].actions
    assert recorded.shape == (4, 50)
    for key in keys:
        assert np.array_equal(recorded[:, action.field(key)], numbers(item, key, 103, 4))
    chosen = ["action.psm2.joint_position", "action.psm2.gripper"]
    arm = open_h.load(COLDCUT, root, action=chosen)
    assert arm.spec.action.field_names == chosen and arm.spec.action.dim == 7
    assert open_h.load(COLDCUT, root, action="action.ecm.joint_position").spec.action.dim == 4


def test_load_passes_selections_on_to_the_lerobot_reader(tmp_path):
    item = open_h.entry(PIERCE)
    root = write_subdataset(tmp_path, PIERCE, episodes=[0, 1])
    dataset = open_h.load(PIERCE, root, episodes=[1], state={"pose": "observation.state"})
    assert len(dataset) == 1 and dataset[0].meta["episode_index"] == 1
    assert list(dataset.spec.state) == ["pose"]
    pose = dataset[0].obs(2)["state"]["pose"]
    assert np.array_equal(pose, numbers(item, "observation.state", 1, 6)[2])
    with pytest.raises(surgkit.SurgKitError, match="no feature 'action.joints'"):
        open_h.load(PIERCE, root, action="action.joints")
    os.remove(os.path.join(root, PIERCE, "data", "chunk-000", "episode_000000.parquet"))
    partial = open_h.load(PIERCE, root, episodes=[0])  # named, although it is not there
    with pytest.raises(surgkit.SurgKitError, match="cannot read .*episode_000000.parquet"):
        partial[0].actions


def test_download_then_load_share_one_root(hub, tmp_path):
    hub.source = write_subdataset(tmp_path / "hub", PIERCE, episodes=[0, 1])
    dest = str(tmp_path / "local")
    directory = open_h.download(PIERCE, dest, episodes=1, cameras=[])
    assert sorted(os.listdir(os.path.join(directory, "meta"))) == [
        "episodes.jsonl", "info.json", "tasks.jsonl"
    ]
    dataset = open_h.load(PIERCE, dest)
    assert len(dataset) == 1 and dataset[0].meta["episode_index"] == 0
    assert np.array_equal(dataset[0].actions, numbers(open_h.entry(PIERCE), "action", 0, 6))
    open_h.download(PIERCE, dest, episodes=2, cameras=[])
    assert len(open_h.load(PIERCE, dest)) == 2


# -- command line -------------------------------------------------------------


def test_cli_open_h_list_prints_a_table_and_totals(capsys):
    assert main(["open-h", "list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == [
        "sub-dataset", "robot", "episodes", "hours", "cameras", "action", "readable"
    ]
    assert len(lines) == 2 + 165 + 2 and lines[-2] == ""
    assert lines[-1].startswith("165 sub-datasets, ")
    assert lines[-1].endswith("(catalogue of {})".format(open_h.snapshot_date()))
    rows = {line.split()[0]: line.split() for line in lines[2:-2]}
    assert rows[TISSUE][1:3] == ["dvrk", "75"] and rows[TISSUE][-3:] == ["4", "action", "yes"]
    assert rows[COLDCUT][-4:] == ["3", "11", "keys", "yes"]  # eleven action features
    assert rows[UNREADABLE[1]][-1] == "NO"
    no_robot = "Ultrasound/balgrist/ultrabones_lerobot_dataset_full_2_synthetic_robot_2"
    assert open_h.entry(no_robot)["robot_type"] is None and rows[no_robot][1] == "-"


def test_cli_open_h_list_filters(capsys):
    assert main(["open-h", "list", "hamlyn/tissue_lifting"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5 and lines[2].split()[0] == TISSUE
    expected = "1 sub-datasets, 75 episodes, 0 hours (catalogue of {})"
    assert lines[-1] == expected.format(open_h.snapshot_date())
    assert main(["open-h", "list", "--category", "Endoscopy", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert len(found) == 8 and {e["category"] for e in found} == {"Endoscopy"}
    assert all(e["readable"] and "hours" in e for e in found)
    assert main(["open-h", "list", "--robot", "dvrk", "--category", "Surgical", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert len(found) == 48  # two of the fifty dVRK sub-datasets are ultrasound recordings
    assert {e["category"] for e in found} == {"Surgical"}
    with pytest.raises(SystemExit):
        main(["open-h", "list", "--category", "Dental"])


def test_cli_open_h_info_prints_the_entry(capsys):
    assert main(["open-h", "info", TISSUE]) == 0
    assert json.loads(capsys.readouterr().out) == open_h.entry(TISSUE)
    assert main(["open-h", "info", "Surgical/hamlyn/tissue_lift"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: Open-H has no sub-dataset") and "did you mean" in err
    assert "Traceback" not in err


def test_cli_open_h_without_a_subcommand_shows_usage(capsys):
    assert main(["open-h"]) == 2
    assert "usage: surgkit open-h {list,info,download}" in capsys.readouterr().err


def test_cli_open_h_download(hub, capsys, tmp_path):
    dest = str(tmp_path / "open-h")
    code = main(
        ["open-h", "download", TISSUE, "--dest", dest, "--episodes", "2",
         "--camera", "observation.images.color", "--camera", "observation.images.depth"]
    )
    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(hub.fetched) == 3 + 2 * (1 + 2)
    assert lines == ["fetching " + name for name in hub.fetched] + [
        "done: " + os.path.join(dest, TISSUE)
    ]
    assert not [name for name in hub.fetched if "wrist" in name]
    assert main(["open-h", "download", TISSUE, "--dest", dest]) == 0  # one episode, every camera
    assert len(capsys.readouterr().out.splitlines()) == 2 + 1  # its two wrist videos; done
    assert main(["open-h", "download", TISSUE, "--dest", dest, "--episodes", "76"]) == 1
    assert "there is no episode 75" in capsys.readouterr().err


def test_cli_openloop_reads_an_open_h_subdataset(capsys, tmp_path):
    root = write_subdataset(tmp_path, PIERCE, episodes=[1])
    base = ["openloop", PIERCE, "--open-h", root]
    assert main(base + ["--policy", "zero", "--policy", "mean-action"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "open-h/{}: 1 episodes, action dim 14".format(PIERCE)
    rows = [line.split()[:3] for line in lines[3:5]]  # policy, episodes, errors
    assert rows == [["zero", "1", "0"], ["mean-action", "1", "0"]]
    assert main(base + ["--policy", "zero", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)[0]
    recorded = numbers(open_h.entry(PIERCE), "action", 1, 6)
    assert summary["dataset"] == "open-h/" + PIERCE
    assert summary["mae"]["mean"] == pytest.approx(np.abs(recorded).mean())
    assert main(["openloop", PIERCE, "--open-h", str(tmp_path / "empty"), "--policy", "zero"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "is not downloaded under" in err


def test_cli_openloop_can_choose_one_action_feature_of_an_open_h_subdataset(capsys, tmp_path):
    root = write_subdataset(tmp_path, COLDCUT, episodes=[0], length=4)
    assert main(["openloop", COLDCUT, "--open-h", root, "--policy", "zero"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].endswith(": 1 episodes, action dim 50")
    assert "MAE per action field" in out and "action.psm1.gripper" in out
    code = main(
        ["openloop", COLDCUT, "--open-h", root, "--action", "action.psm1.joint_position",
         "--policy", "zero"]
    )
    assert code == 0
    assert capsys.readouterr().out.splitlines()[0].endswith(": 1 episodes, action dim 6")


# -- real data, when a sample has been downloaded -----------------------------
#
# Set SURGKIT_TEST_OPEN_H_DIR to the directory given to `surgkit open-h download --dest`.
# Sub-datasets that are not under it are skipped.

SAMPLE_DIR = os.environ.get("SURGKIT_TEST_OPEN_H_DIR")
SURGSYNC = "Surgical/jhu/lcsr/smarts/SurgSync-multitask/P1"
SAMPLE = [
    TISSUE,
    "Ultrasound/balgrist/sonogym_open_h_us_guidance_l1",
    SURGSYNC,
    "Endoscopy/cuhk/openh_dataset_full/track_orange_lesion",
]
real_data = pytest.mark.skipif(
    not SAMPLE_DIR, reason="set SURGKIT_TEST_OPEN_H_DIR to a directory of downloaded Open-H data"
)
# SurgSync declares two states that its files do not hold; the reader says so and goes on.
undeclared_states = pytest.mark.filterwarnings("ignore:.*declared in meta/info.json but missing")


def load_sample(path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("imageio.v3")
    pytest.importorskip("imageio_ffmpeg")
    directory = os.path.join(SAMPLE_DIR, path)
    tables = glob.glob(os.path.join(directory, "data", "*", "*.parquet"))
    if not tables:
        pytest.skip("no episode of {} is under {}".format(path, SAMPLE_DIR))
    dataset = open_h.load(path, SAMPLE_DIR)
    assert dataset.name == "open-h/" + path and len(dataset) == len(tables)
    return dataset


@real_data
@undeclared_states
@pytest.mark.parametrize("path", SAMPLE)
def test_downloaded_sample_loads_with_sane_shapes(path):
    item = open_h.entry(path)
    dataset = load_sample(path)
    spec = dataset.spec
    widths = item["actions"]
    assert spec.action.dim == (widths["action"] if "action" in widths else sum(widths.values()))
    assert spec.control_hz == item["fps"] and spec.robot == item["robot_type"]
    assert spec.images and {s.description for s in spec.images.values()} <= set(item["cameras"])
    for episode in dataset:
        steps = len(episode)
        assert steps > 0 and steps == episode.meta["length"] == episode.observations
        assert episode.actions.dtype == np.float32
        assert episode.actions.shape == (steps, spec.action.dim)
        assert np.isfinite(episode.actions).all()
        assert episode.instruction.strip()
        for t in (0, steps - 1):
            obs = episode.obs(t)
            surgkit.check_obs(obs, spec)
            assert obs["instruction"] == episode.instruction
            assert set(obs["images"]) == set(spec.images)
            for camera, image in obs["images"].items():
                assert image.shape == spec.images[camera].shape and image.max() > 0
            assert obs["state"] and set(obs["state"]) <= set(spec.state)
            for name, value in obs["state"].items():
                assert value.shape == spec.state[name].shape
        episode.release()


# The published SurgSync videos hold one frame more than the episode has steps
# (11 frames, 10 rows in episode 0); the loader matches them by frame_index and says so.
@real_data
@undeclared_states
@pytest.mark.filterwarnings("ignore:.* steps but .* frames of ")
@pytest.mark.parametrize("path", SAMPLE)
def test_downloaded_sample_has_one_video_frame_per_step(path):
    dataset = load_sample(path)
    for episode in dataset:
        counts = {camera: len(episode.frames(camera)) for camera in dataset.spec.images}
        assert counts == {camera: len(episode) for camera in dataset.spec.images}
        episode.release()


@real_data
@undeclared_states
@pytest.mark.parametrize("path", SAMPLE)
def test_downloaded_sample_can_be_scored_open_loop(path):
    dataset = load_sample(path)
    lengths = [e.meta["length"] for e in dataset]  # from the metadata: nothing is decoded
    for policy in (surgkit.load("zero"), mean_action_policy(dataset)):
        report = evaluate_open_loop(policy, dataset, stride=25)
        assert [e.error for e in report.episodes] == [None] * len(dataset)
        summary = report.summary()
        assert summary["episodes"] == len(dataset) and summary["errors"] == 0
        assert summary["queries"] == sum(-(-length // 25) for length in lengths)
        assert np.isfinite(summary["mae"]["mean"]) and np.isfinite(summary["rmse"]["mean"])
        assert summary["mae"]["mean"] >= 0.0
