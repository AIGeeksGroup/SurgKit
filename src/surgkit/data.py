"""Recorded trajectories: collect them from a simulator, or read existing datasets.

A :class:`Dataset` is a list of :class:`Episode` objects sharing one
:class:`~surgkit.types.EnvSpec`.  An episode gives the observation the robot
saw at every step, in SurgKit's canonical format, and the action that was
taken there.  That is all an *open-loop* evaluation needs: show a policy the
recorded observations and compare what it would have done with what was done
(:func:`surgkit.evaluate_open_loop`).  No simulator is involved, so the same
code evaluates a model on real surgical recordings.

Two sources:

* :func:`collect` runs a policy in an environment and writes the episodes in
  SurgKit's own format (one compressed ``.npz`` per episode plus
  ``dataset.json``); :func:`load` reads it back.
* :func:`load_lerobot` reads a dataset in LeRobot's v2 layout, the format of
  Open-H and of most public robot-learning data.  It needs ``pyarrow``, and
  ``imageio`` with ffmpeg for datasets that store cameras as video
  (``pip install surgkit[data]``).

Episodes load their arrays on first use and a dataset keeps none of them, so
iterating over a large dataset holds one episode in memory at a time.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import warnings
from dataclasses import replace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Union

import numpy as np

from .errors import SurgKitError
from .types import ActionField, ActionSpec, ArraySpec, EnvSpec, Observation, to_uint8_image

FORMAT = "surgkit-trajectories-1"
_INDEX = "dataset.json"

Arrays = Dict[str, np.ndarray]


class Episode:
    """One recorded trajectory of ``len(episode)`` actions.

    ``obs(t)`` is the observation in which ``actions[t]`` was taken.  Episodes
    recorded by SurgKit also keep the observation after the last action, at
    ``t == len(episode)``.
    """

    def __init__(
        self,
        loader: Callable[[], Arrays],
        *,
        index: int = 0,
        instruction: str = "",
        meta: Optional[Mapping[str, Any]] = None,
        action_loader: Optional[Callable[[], np.ndarray]] = None,
    ) -> None:
        self._loader = loader
        self._action_loader = action_loader
        self._arrays: Optional[Arrays] = None
        self._actions: Optional[np.ndarray] = None
        self.index = int(index)
        self.instruction = str(instruction)
        self.meta: Dict[str, Any] = dict(meta or {})

    def _data(self) -> Arrays:
        if self._arrays is None:
            self._arrays = self._loader()
        return self._arrays

    @property
    def actions(self) -> np.ndarray:
        """The actions taken, ``float32 (T, dim)``.

        Where the storage allows it, this reads the actions without decoding
        the episode's images.
        """
        if self._arrays is None and self._action_loader is not None:
            if self._actions is None:
                self._actions = self._action_loader()
            return self._actions
        return self._data()["action"]

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    @property
    def observations(self) -> int:
        """How many observations are stored (``T`` or ``T + 1``)."""
        data = self._data()
        lengths = [v.shape[0] for k, v in data.items() if k.startswith(("state.", "image."))]
        return min(lengths) if lengths else len(self)

    def obs(self, t: int) -> Observation:
        data = self._data()
        if not 0 <= t < self.observations:
            raise IndexError("episode {} has no observation {}".format(self.index, t))
        images, state = {}, {}
        for key, value in data.items():
            if key.startswith("image."):
                images[key[6:]] = to_uint8_image(value[t])
            elif key.startswith("state."):
                state[key[6:]] = np.ascontiguousarray(value[t], dtype=np.float32).reshape(-1)
        return {"images": images, "state": state, "instruction": self.instruction}

    def frames(self, camera: str) -> np.ndarray:
        """All stored frames of one camera, ``uint8 (N, H, W, 3)``."""
        try:
            return self._data()["image." + camera]
        except KeyError:
            raise KeyError("episode {} has no camera {!r}".format(self.index, camera)) from None

    def release(self) -> None:
        """Drop the loaded arrays; they are read again on next use."""
        self._arrays = None
        self._actions = None


class Dataset:
    """Episodes that share one spec.  Index it, iterate over it, take ``len``."""

    def __init__(
        self,
        spec: EnvSpec,
        episodes: Sequence[Callable[[], Episode]],
        *,
        name: str = "",
        info: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.spec = spec
        self._episodes = list(episodes)
        self.name = name or spec.id
        self.info: Dict[str, Any] = dict(info or {})

    def __len__(self) -> int:
        return len(self._episodes)

    def __getitem__(self, i: int) -> Episode:
        return self._episodes[i]()

    def __iter__(self) -> Iterator[Episode]:
        for make in self._episodes:
            yield make()

    def __repr__(self) -> str:
        return "<Dataset {} episodes={} action_dim={}>".format(self.name, len(self), self.spec.action.dim)

    def mean_action(self, episodes: Optional[int] = None) -> np.ndarray:
        """The mean recorded action, ``float32 (dim,)``; over the first ``episodes`` if given."""
        total = np.zeros(self.spec.action.dim, dtype=np.float64)
        count = 0
        for i, episode in enumerate(self):
            if episodes is not None and i >= episodes:
                break
            total += episode.actions.sum(axis=0)
            count += len(episode)
        if count == 0:
            raise SurgKitError("the dataset has no actions to average")
        return (total / count).astype(np.float32)


# -- SurgKit's own format --------------------------------------------------------


class TrajectoryRecorder:
    """Keeps every observation and action of an episode.

    It has the interface :func:`surgkit.rollout` expects of a recorder.
    """

    def __init__(self, images: bool = True, cameras: Optional[Sequence[str]] = None) -> None:
        self.keep_images = bool(images)
        self.cameras = None if cameras is None else set(cameras)
        self.clear()

    def clear(self) -> None:
        self.actions: List[np.ndarray] = []
        self.rewards: List[float] = []
        self.states: Dict[str, List[np.ndarray]] = {}
        self.images: Dict[str, List[np.ndarray]] = {}
        self.instruction = ""

    def add(self, env: Any, obs: Observation, action: Optional[np.ndarray], reward: Optional[float]) -> None:
        if action is not None:
            self.actions.append(np.asarray(action, dtype=np.float32))
            self.rewards.append(float(reward or 0.0))
        elif obs.get("instruction"):
            self.instruction = str(obs["instruction"])
        for name, value in obs["state"].items():
            self.states.setdefault(name, []).append(np.asarray(value, dtype=np.float32))
        if self.keep_images:
            for name, value in obs["images"].items():
                if self.cameras is None or name in self.cameras:
                    self.images.setdefault(name, []).append(np.asarray(value, dtype=np.uint8))

    def arrays(self) -> Arrays:
        dim = self.actions[0].shape[0] if self.actions else 0
        out: Arrays = {
            "action": np.asarray(self.actions, dtype=np.float32).reshape(len(self.actions), dim),
            "reward": np.asarray(self.rewards, dtype=np.float32),
        }
        for name, values in self.states.items():
            out["state." + name] = np.stack(values)
        for name, values in self.images.items():
            out["image." + name] = np.stack(values)
        return out


def collect(
    env: Any,
    policy: Any,
    out: str,
    *,
    episodes: int = 10,
    base_seed: int = 0,
    images: bool = True,
    cameras: Optional[Sequence[str]] = None,
    only_successful: bool = False,
    max_steps: Optional[int] = None,
    n_action_steps: Optional[int] = None,
    policy_name: Optional[str] = None,
    overwrite: bool = False,
    log: Optional[Callable[[str], None]] = None,
) -> Dataset:
    """Run ``policy`` in ``env`` and store ``episodes`` trajectories under ``out``.

    Episode ``i`` uses seed ``base_seed + i``.  With ``only_successful``,
    episodes that do not end in success are discarded and further seeds are
    tried (at most five times ``episodes`` attempts), which is the usual way to
    record demonstrations from a scripted expert.
    """
    index_path = os.path.join(out, _INDEX)
    if os.path.exists(index_path) and not overwrite:
        raise SurgKitError(
            "{} already holds a dataset; pass overwrite=True or choose another directory".format(out)
        )
    # Episodes are written to a scratch directory inside ``out`` and moved into
    # place at the end, so a run that fails leaves an existing dataset as it was.
    os.makedirs(out, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix=".collect-", dir=out)
    try:
        return _collect_into(
            scratch, out, env, policy, episodes, base_seed, images, cameras, only_successful,
            max_steps, n_action_steps, policy_name, log,
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _collect_into(
    scratch: str,
    out: str,
    env: Any,
    policy: Any,
    episodes: int,
    base_seed: int,
    images: bool,
    cameras: Optional[Sequence[str]],
    only_successful: bool,
    max_steps: Optional[int],
    n_action_steps: Optional[int],
    policy_name: Optional[str],
    log: Optional[Callable[[str], None]],
) -> Dataset:
    from .eval.runner import rollout

    index_path = os.path.join(out, _INDEX)
    recorder = TrajectoryRecorder(images=images, cameras=cameras)
    name = policy_name or getattr(policy, "name", "") or type(policy).__name__
    policy.bind(env)
    records: List[Dict[str, Any]] = []
    attempts = 0
    limit = episodes * 5 if only_successful else episodes
    while len(records) < episodes and attempts < limit:
        seed = base_seed + attempts
        attempts += 1
        result = rollout(
            env,
            policy,
            seed=seed,
            max_steps=max_steps,
            n_action_steps=n_action_steps,
            recorder=recorder,
            policy_name=name,
        )
        if only_successful and not result.success:
            if log:
                log("seed {}: not successful, discarded".format(seed))
            continue
        filename = "episode_{:06d}.npz".format(len(records))
        np.savez_compressed(os.path.join(scratch, filename), **recorder.arrays())
        records.append(
            {
                "file": filename,
                "seed": seed,
                "length": result.length,
                "success": result.success,
                "return": result.episode_return,
                "instruction": recorder.instruction or env.spec.instruction,
            }
        )
        if log:
            log("seed {}: {} steps, success={} -> {}".format(seed, result.length, result.success, filename))
    if len(records) < episodes:
        raise SurgKitError(
            "only {} of {} episodes succeeded in {} attempts".format(len(records), episodes, attempts)
        )
    spec = env.spec
    kept = {k: v for k, v in spec.images.items() if images and (cameras is None or k in cameras)}
    index = {
        "format": FORMAT,
        "spec": replace(spec, images=kept).to_dict(),
        "policy": name,
        "only_successful": bool(only_successful),
        "episodes": records,
    }
    with open(os.path.join(scratch, _INDEX), "w") as handle:
        json.dump(index, handle, indent=2)
    # Replace whatever dataset was there: index first, so that an interruption
    # here leaves a directory that is not a dataset rather than a mixed one.
    if os.path.exists(index_path):
        os.remove(index_path)
    for old in os.listdir(out):
        if old.startswith("episode_") and old.endswith(".npz"):
            os.remove(os.path.join(out, old))
    for record in records:
        os.replace(os.path.join(scratch, record["file"]), os.path.join(out, record["file"]))
    os.replace(os.path.join(scratch, _INDEX), index_path)
    return load(out)


def load(path: str) -> Dataset:
    """Read a dataset written by :func:`collect`."""
    index_path = os.path.join(path, _INDEX)
    try:
        with open(index_path) as handle:
            index = json.load(handle)
    except OSError:
        hint = ""
        if os.path.exists(os.path.join(path, "meta", "info.json")):
            hint = "; this looks like a LeRobot dataset, use load_lerobot() or --lerobot"
        raise SurgKitError("{} is not a SurgKit dataset (no {}){}".format(path, _INDEX, hint)) from None
    if index.get("format") != FORMAT:
        raise SurgKitError("{} has format {!r}, expected {!r}".format(index_path, index.get("format"), FORMAT))
    spec = EnvSpec.from_dict(index["spec"])

    def make(i: int, record: Dict[str, Any]) -> Callable[[], Episode]:
        def loader() -> Arrays:
            with np.load(os.path.join(path, record["file"])) as archive:
                return {key: archive[key] for key in archive.files}

        meta = {k: v for k, v in record.items() if k not in ("file", "instruction")}
        return lambda: Episode(
            loader, index=i, instruction=record.get("instruction") or spec.instruction, meta=meta
        )

    return Dataset(
        spec,
        [make(i, r) for i, r in enumerate(index["episodes"])],
        name=os.path.basename(os.path.normpath(path)),
        info={"policy": index.get("policy"), "path": path},
    )


# -- LeRobot v2 --------------------------------------------------------------------


def load_lerobot(
    root: str,
    *,
    action: Union[str, Sequence[str]] = "action",
    cameras: Optional[Mapping[str, str]] = None,
    state: Optional[Mapping[str, str]] = None,
    instruction: Optional[str] = None,
    episodes: Optional[Sequence[int]] = None,
    name: Optional[str] = None,
) -> Dataset:
    """Read a dataset in LeRobot's v2 layout (``meta/info.json``, one parquet file per episode).

    By default every feature named ``observation.images.<cam>`` becomes the
    camera ``<cam>``, every other numeric ``observation.<x>`` feature becomes
    the state entry ``<x>``, and the feature ``action`` is the action.
    ``cameras`` and ``state`` (``{SurgKit name: feature name}``) select and
    rename instead; ``episodes`` restricts the dataset to those episode
    indices.  ``action`` may be a list of features, which are concatenated in
    that order and become the named fields of the action (some datasets store
    ``action.psm1.joint_position``, ``action.psm2...`` instead of one vector).

    The task instruction of an episode comes from ``meta/tasks.jsonl``; where
    a dataset has no tasks, from the string feature named by ``instruction``
    (default: ``instruction.text`` or ``language_instruction`` if present).

    The dataset's actions are passed through untouched.  Whether they are
    absolute poses, deltas or joint targets is a property of the dataset;
    check it against what the policy outputs before reading anything into an
    error.
    """
    info_path = os.path.join(root, "meta", "info.json")
    try:
        with open(info_path) as handle:
            info = json.load(handle)
    except OSError:
        raise SurgKitError("{} is not a LeRobot dataset (no meta/info.json)".format(root)) from None
    version = str(info.get("codebase_version", ""))
    if not version.startswith("v2"):
        raise SurgKitError(
            "{} is LeRobot {}; only the v2 layout (one parquet file per episode) is supported".format(
                root, version or "of an unknown version"
            )
        )
    features: Dict[str, Dict[str, Any]] = info.get("features", {})
    action_keys = [action] if isinstance(action, str) else list(action)
    for key in action_keys:
        if key not in features:
            candidates = sorted(k for k in features if k == "action" or k.startswith("action."))
            raise SurgKitError(
                "{} has no feature {!r}; its action features are {}. Pass action=[...] to choose.".format(
                    root, key, candidates or "none"
                )
            )
    if instruction is None:
        instruction = next((k for k in ("instruction.text", "language_instruction") if k in features), None)
    elif instruction not in features:
        raise SurgKitError("{} has no feature {!r}".format(root, instruction))

    def is_image(key: str) -> bool:
        return features[key].get("dtype") in ("image", "video")

    if cameras is None:
        cameras = {
            key.split("observation.images.", 1)[-1].split("observation.", 1)[-1]: key
            for key in features
            if key.startswith("observation.") and is_image(key)
        }
    explicit_state = state is not None
    if state is None:
        state = {
            key.split("observation.", 1)[1]: key
            for key in features
            if key.startswith("observation.") and not is_image(key)
            and features[key].get("dtype", "").startswith(("float", "int"))
        }
    for label, mapping in (("camera", cameras), ("state", state)):
        for feature in mapping.values():
            if feature not in features:
                raise SurgKitError("{} has no {} feature {!r}".format(root, label, feature))

    records = _jsonl(os.path.join(root, "meta", "episodes.jsonl"))
    if not records:  # some datasets ship no episode list; the count is in info.json
        records = [{"episode_index": i} for i in range(int(info.get("total_episodes", 0)))]
    tasks = {t.get("task_index"): t.get("task", "") for t in _jsonl(os.path.join(root, "meta", "tasks.jsonl"))}
    if episodes is not None:
        wanted = {int(i) for i in episodes}
        records = [r for r in records if int(r["episode_index"]) in wanted]
        missing = wanted - {int(r["episode_index"]) for r in records}
        if missing:
            raise SurgKitError("{} has no episode(s) {}".format(root, sorted(missing)))
    chunk_size = int(info.get("chunks_size", 1000))
    data_template = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    video_template = info.get("video_path")

    def data_file(episode_index: int) -> str:
        place = {"episode_chunk": episode_index // chunk_size, "episode_index": episode_index}
        return os.path.join(root, data_template.format(**place))

    if not explicit_state and records:
        # Metadata and files disagree in some published datasets (for example
        # in the capitalisation of a feature name).  Describe what is stored.
        stored = _parquet_columns(data_file(int(records[0]["episode_index"])))
        absent = sorted(key for key in state.values() if stored is not None and key not in stored)
        if absent:
            warnings.warn(
                "{}: declared in meta/info.json but missing from the data, left out: {}".format(
                    root, ", ".join(absent)
                ),
                stacklevel=2,
            )
            state = {entry: key for entry, key in state.items() if key not in absent}

    def flat(shape: Sequence[int]) -> int:
        return int(np.prod([int(n) for n in shape])) if shape else 1

    fields = []
    offset = 0
    for key in action_keys:
        width = flat(features[key].get("shape", []))
        fields.append(ActionField(key, offset, offset + width))
        offset += width
    action_dim = offset
    control = "dataset actions ({})".format(", ".join(action_keys))
    names = features[action_keys[0]].get("names")
    if (
        len(action_keys) == 1
        and isinstance(names, (list, tuple))
        and len(names) == action_dim
        and all(isinstance(n, str) for n in names)
    ):
        control += ": " + ", ".join(names)
    spec = EnvSpec(
        id="lerobot/{}".format(name or os.path.basename(os.path.normpath(root))),
        simulator="lerobot",
        task=name or os.path.basename(os.path.normpath(root)),
        action=ActionSpec.box(
            action_dim, -np.inf, np.inf, fields=fields if len(fields) > 1 else (), control=control
        ),
        images={
            cam: ArraySpec(_image_shape(features[key]), "uint8", key) for cam, key in cameras.items()
        },
        state={
            entry: ArraySpec((flat(features[key].get("shape", [])),), "float32", key)
            for entry, key in state.items()
        },
        robot=str(info.get("robot_type") or ""),
        control_hz=float(info["fps"]) if info.get("fps") else None,
        extras={"lerobot_version": version},
    )

    def make(i: int, record: Dict[str, Any]) -> Callable[[], Episode]:
        episode_index = int(record["episode_index"])
        place = {"episode_chunk": episode_index // chunk_size, "episode_index": episode_index}

        def actions_of(table: Any) -> np.ndarray:
            present = set(table.schema.names)
            for key in action_keys:
                if key not in present:
                    raise SurgKitError(
                        "episode {} of {} has no column {!r}, although meta/info.json declares it".format(
                            episode_index, root, key
                        )
                    )
            return np.concatenate([_column(table, key, np.float32) for key in action_keys], axis=1)

        def action_loader() -> np.ndarray:
            path = data_file(episode_index)
            stored = _parquet_columns(path)
            wanted = None if stored is None else [key for key in action_keys if key in stored]
            return actions_of(_read_parquet(path, wanted))

        def loader() -> Arrays:
            table = _read_parquet(data_file(episode_index))
            out: Arrays = {"action": actions_of(table)}
            present = set(table.schema.names)
            rows = table.num_rows
            for entry, key in state.items():
                if key not in present:
                    # Metadata and files disagree in some published datasets
                    # (for example in the capitalisation of a feature name).
                    if explicit_state:
                        raise SurgKitError(
                            "episode {} of {} has no column {!r}, although meta/info.json declares it".format(
                                episode_index, root, key
                            )
                        )
                    warnings.warn(
                        "{}: feature {!r} is declared in meta/info.json but missing from the data; "
                        "skipped".format(root, key),
                        stacklevel=2,
                    )
                    continue
                out["state." + entry] = _column(table, key, np.float32)
            for cam, key in cameras.items():
                if features[key].get("dtype") == "video":
                    if not video_template:
                        raise SurgKitError("{} stores {} as video but has no video_path".format(root, key))
                    frames = _read_video(os.path.join(root, video_template.format(video_key=key, **place)))
                    if len(frames) != rows:
                        frames = _align_frames(frames, table, rows, root, episode_index, key)
                    out["image." + cam] = frames
                else:
                    out["image." + cam] = _decode_images(table, key, root)
            return out

        listed = record.get("tasks") or []
        text = listed[0] if listed else tasks.get(record.get("task_index"), "")
        if not text and len(tasks) == 1:  # no per-episode task, and only one to choose from
            text = next(iter(tasks.values()))
        meta = {"episode_index": episode_index, "length": record.get("length")}

        def build() -> Episode:
            words = str(text or "")
            if not words and instruction:
                column = _read_parquet(data_file(episode_index), [instruction])
                values = column.column(instruction).to_pylist()
                first = values[0] if values else ""
                words = str(first[0] if isinstance(first, (list, tuple)) and first else first or "")
            return Episode(loader, index=i, instruction=words, meta=meta, action_loader=action_loader)

        return build

    return Dataset(
        spec,
        [make(i, r) for i, r in enumerate(records)],
        name=name or os.path.basename(os.path.normpath(root)),
        info={"path": root, "fps": info.get("fps"), "features": sorted(features)},
    )


def _jsonl(path: str) -> List[Dict[str, Any]]:
    try:
        with open(path) as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except OSError:
        return []


def _image_shape(feature: Mapping[str, Any]) -> tuple:
    shape = [int(n) for n in feature.get("shape", [])]
    names = feature.get("names") or []
    if len(shape) == 3 and list(names)[:1] in (["channel"], ["channels"]):
        shape = [shape[1], shape[2], shape[0]]  # stored as (C, H, W)
    return tuple(shape) if len(shape) == 3 else (0, 0, 3)


def _read_parquet(path: str, columns: Optional[List[str]] = None) -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SurgKitError("reading LeRobot datasets needs pyarrow: pip install surgkit[data]") from None
    try:
        return pq.read_table(path, columns=columns)
    except OSError as exc:
        raise SurgKitError(
            "cannot read {} ({}); if the dataset was downloaded in part, this episode may be missing".format(
                path, exc
            )
        ) from None


def _parquet_columns(path: str) -> Optional[set]:
    """Column names of a parquet file, or ``None`` if it cannot be read (yet)."""
    try:
        import pyarrow.parquet as pq

        return set(pq.read_schema(path).names)
    except (ImportError, OSError):
        return None


def _align_frames(frames: np.ndarray, table: Any, rows: int, root: str, episode: int, key: str) -> np.ndarray:
    """Match video frames to the rows of an episode whose counts differ.

    Some published episodes hold a frame more (or fewer) than they have steps.
    The dataset's own ``frame_index`` column says which frame belongs to which
    row; without a usable one the surplus at the end is dropped.
    """
    how = "kept the first {}".format(min(rows, len(frames)))
    chosen = frames[:rows]
    if "frame_index" in table.schema.names:
        index = np.asarray(table.column("frame_index").to_pylist()).reshape(-1)
        if len(index) == rows and index.min() >= 0 and index.max() < len(frames):
            chosen = frames[index.astype(int)]
            how = "selected by frame_index"
    warnings.warn(
        "{}: episode {} has {} steps but {} frames of {}; {}".format(
            root, episode, rows, len(frames), key, how
        ),
        stacklevel=3,
    )
    return chosen


def _column(table: Any, key: str, dtype: Any) -> np.ndarray:
    values = table.column(key).to_pylist()
    arr = np.asarray(values, dtype=dtype)
    return arr.reshape(len(values), -1)


def _decode_images(table: Any, key: str, root: str) -> np.ndarray:
    """Frames of an ``image`` feature: encoded bytes in the table, or files beside it."""
    try:
        from PIL import Image
    except ImportError:
        raise SurgKitError("decoding dataset images needs Pillow: pip install surgkit[data]") from None
    frames = []
    for item in table.column(key).to_pylist():
        if isinstance(item, dict) and item.get("bytes"):
            source: Union[str, io.BytesIO] = io.BytesIO(item["bytes"])
        elif isinstance(item, dict) and item.get("path"):
            source = item["path"] if os.path.isabs(item["path"]) else os.path.join(root, item["path"])
        elif isinstance(item, (bytes, bytearray)):
            source = io.BytesIO(bytes(item))
        else:
            raise SurgKitError("cannot decode the images of feature {!r}".format(key))
        with Image.open(source) as image:
            frames.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
    return np.stack(frames)


def _read_video(path: str) -> np.ndarray:
    try:
        import imageio.v3 as iio
    except ImportError:
        raise SurgKitError(
            "this dataset stores cameras as video; reading it needs imageio with ffmpeg: "
            "pip install surgkit[data]"
        ) from None
    try:
        frames = iio.imread(path)
    except Exception as exc:  # imageio raises backend-specific errors
        raise SurgKitError("cannot decode {}: {}".format(path, exc)) from None
    frames = np.asarray(frames)
    if frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, axis=3)
    return np.ascontiguousarray(frames[..., :3], dtype=np.uint8)
