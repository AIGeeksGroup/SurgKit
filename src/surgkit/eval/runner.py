"""Run a policy in an environment and record what happened."""

from __future__ import annotations

import json
import os
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..frameworks.base import Policy
from ..simulators.base import SurgEnv
from . import stats

#: Episode length used when neither the caller nor the environment sets one.
DEFAULT_MAX_STEPS = 1000


@dataclass
class EpisodeResult:
    """Outcome of one episode.  All fields are JSON values."""

    env_id: str
    policy: str
    seed: Optional[int]
    #: Success flag at the last step; ``None`` if the simulator does not report one.
    success: Optional[bool]
    #: Whether success was reported at any step of the episode.
    success_ever: Optional[bool]
    episode_return: float
    length: int
    terminated: bool
    truncated: bool
    #: Final value of every entry of ``info["metrics"]``.
    metrics: Dict[str, float] = field(default_factory=dict)
    wall_time_s: float = 0.0
    env_time_s: float = 0.0
    policy_time_s: float = 0.0
    policy_calls: int = 0
    #: Text of the exception if the episode did not finish.
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EpisodeResult":
        names = cls.__dataclass_fields__  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in names})


class Recorder:
    """Collects the frames and signals of one episode and writes them to disk.

    ``camera`` names the observation image to record; with ``None`` the
    environment's ``render()`` view is used, falling back to the first camera.
    Files written by :meth:`save`: ``<stem>.npz`` (actions, rewards, state
    vectors) and, if frames were kept, ``<stem>.mp4`` or ``<stem>.gif``.
    """

    def __init__(self, camera: Optional[str] = None, frames: bool = True, every: int = 1) -> None:
        self.camera = camera
        self.keep_frames = frames
        self.every = max(int(every), 1)
        self.clear()

    def clear(self) -> None:
        self.frames: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.rewards: List[float] = []
        self.states: Dict[str, List[np.ndarray]] = {}
        self._t = 0

    def add(self, env: SurgEnv, obs: Dict[str, Any], action: Optional[np.ndarray], reward: Optional[float]) -> None:
        if action is not None:
            self.actions.append(np.asarray(action, dtype=np.float32))
            self.rewards.append(float(reward or 0.0))
        for name, value in obs["state"].items():
            self.states.setdefault(name, []).append(np.asarray(value))
        if self.keep_frames and self._t % self.every == 0:
            frame = None
            if self.camera is not None:
                frame = obs["images"].get(self.camera)
            else:
                frame = env.render()
                if frame is None and obs["images"]:
                    frame = next(iter(obs["images"].values()))
            if frame is not None:
                self.frames.append(np.asarray(frame))
        self._t += 1

    def save(self, stem: str, fps: float = 20.0) -> List[str]:
        os.makedirs(os.path.dirname(os.path.abspath(stem)) or ".", exist_ok=True)
        written = []
        arrays = {
            "actions": np.asarray(self.actions, dtype=np.float32),
            "rewards": np.asarray(self.rewards, dtype=np.float32),
        }
        for name, values in self.states.items():
            try:
                arrays["state." + name] = np.stack(values)
            except ValueError:
                continue  # ragged state, not storable as one array
        np.savez_compressed(stem + ".npz", **arrays)
        written.append(stem + ".npz")
        if self.frames:
            written.append(save_video(self.frames, stem, fps=fps / self.every))
        return written


def save_video(frames: Sequence[np.ndarray], stem: str, fps: float = 20.0) -> str:
    """Write frames as ``<stem>.mp4`` (needs imageio-ffmpeg) or ``<stem>.gif`` (needs Pillow).

    Raises ``RuntimeError`` naming what to install if neither is available.
    """
    try:
        import imageio.v2 as imageio

        path = stem + ".mp4"
        try:
            with imageio.get_writer(path, fps=fps, macro_block_size=1) as writer:
                for frame in frames:
                    writer.append_data(np.asarray(frame))
            return path
        except Exception:
            if os.path.exists(path):
                os.remove(path)
    except ImportError:
        pass
    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError(
            "saving a video needs `pip install surgkit[video]` (mp4) or Pillow (gif)"
        ) from None
    path = stem + ".gif"
    images = [Image.fromarray(np.asarray(f)) for f in frames]
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=max(int(1000.0 / fps), 20), loop=0
    )
    return path


def rollout(
    env: SurgEnv,
    policy: Policy,
    *,
    seed: Optional[int] = None,
    max_steps: Optional[int] = None,
    n_action_steps: Optional[int] = None,
    recorder: Optional[Recorder] = None,
    policy_name: Optional[str] = None,
    on_step: Optional[Callable[[int, Dict[str, Any]], None]] = None,
) -> EpisodeResult:
    """Run one episode and return its outcome.

    ``policy`` must already be bound to ``env`` (:func:`evaluate` does this).
    When the policy returns a chunk of actions, the first ``n_action_steps``
    of it are executed open loop before the policy is asked again (all of the
    chunk if ``n_action_steps`` is ``None``).

    The episode ends at termination, truncation, or after ``max_steps`` steps
    (default: the environment's own limit, else 1000).
    """
    name = policy_name or getattr(policy, "name", "") or type(policy).__name__
    limit = max_steps or env.spec.max_episode_steps or DEFAULT_MAX_STEPS
    dim = env.spec.action.dim
    started = time.perf_counter()
    env_time = 0.0
    policy_time = 0.0
    policy_calls = 0

    tick = time.perf_counter()
    obs, info = env.reset(seed=seed)
    env_time += time.perf_counter() - tick
    policy.reset()
    if recorder is not None:
        recorder.clear()
        recorder.add(env, obs, None, None)

    pending: deque = deque()
    total = 0.0
    length = 0
    terminated = truncated = False
    success: Optional[bool] = _flag(info)
    success_ever: Optional[bool] = success
    metrics: Dict[str, float] = _metrics(info)

    while length < limit:
        if not pending:
            tick = time.perf_counter()
            chunk = np.asarray(policy.act(obs), dtype=np.float32)
            policy_time += time.perf_counter() - tick
            policy_calls += 1
            if chunk.ndim == 1:
                chunk = chunk[None, :]
            if chunk.ndim != 2 or chunk.shape[1] != dim or chunk.shape[0] == 0:
                raise ValueError(
                    "policy {!r} returned actions of shape {}, but {} expects ({},) or (T, {})".format(
                        name, chunk.shape, env.spec.id, dim, dim
                    )
                )
            pending.extend(chunk[:n_action_steps] if n_action_steps else chunk)
        action = pending.popleft()
        tick = time.perf_counter()
        obs, reward, terminated, truncated, info = env.step(action)
        env_time += time.perf_counter() - tick
        total += float(reward)
        length += 1
        flag = _flag(info)
        if flag is not None:
            success = flag
            success_ever = bool(success_ever) or flag
        metrics.update(_metrics(info))
        if recorder is not None:
            recorder.add(env, obs, action, reward)
        if on_step is not None:
            on_step(length, info)
        if terminated or truncated:
            break

    return EpisodeResult(
        env_id=env.spec.id,
        policy=name,
        seed=seed,
        success=success,
        success_ever=success_ever,
        episode_return=total,
        length=length,
        terminated=bool(terminated),
        truncated=bool(truncated) or (length >= limit and not terminated),
        metrics=metrics,
        wall_time_s=time.perf_counter() - started,
        env_time_s=env_time,
        policy_time_s=policy_time,
        policy_calls=policy_calls,
    )


def _flag(info: Dict[str, Any]) -> Optional[bool]:
    if "success" not in info or info["success"] is None:
        return None
    return bool(info["success"])


def _metrics(info: Dict[str, Any]) -> Dict[str, float]:
    out = {}
    for key, value in (info.get("metrics") or {}).items():
        try:
            out[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return out


@dataclass
class EvalReport:
    """Episodes of one policy in one environment, with summary statistics."""

    episodes: List[EpisodeResult]

    @property
    def completed(self) -> List[EpisodeResult]:
        return [e for e in self.episodes if e.error is None]

    def summary(self, confidence: float = 0.95) -> Dict[str, Any]:
        """Aggregate numbers; every interval is at ``confidence``.

        Episodes that raised an error are counted in ``errors`` and excluded
        from every other number, so a crash never passes for a failure or a
        success.
        """
        done = self.completed
        out: Dict[str, Any] = {
            "env_id": self.episodes[0].env_id if self.episodes else "",
            "policy": self.episodes[0].policy if self.episodes else "",
            "episodes": len(done),
            "errors": len(self.episodes) - len(done),
        }
        judged = [e for e in done if e.success is not None]
        if judged:
            k = sum(1 for e in judged if e.success)
            low, high = stats.wilson_interval(k, len(judged), confidence)
            out["success_rate"] = k / len(judged)
            out["success_ci"] = [low, high]
            out["successes"] = k
            out["judged"] = len(judged)
        else:
            out["success_rate"] = None
        out["return"] = stats.summarize([e.episode_return for e in done], confidence=confidence)
        out["length"] = stats.summarize([e.length for e in done], confidence=confidence)
        names = sorted({name for e in done for name in e.metrics})
        out["metrics"] = {
            name: stats.summarize(
                [e.metrics[name] for e in done if name in e.metrics], confidence=confidence
            )
            for name in names
        }
        calls = sum(e.policy_calls for e in done)
        steps = sum(e.length for e in done)
        out["policy_ms_per_call"] = 1000.0 * sum(e.policy_time_s for e in done) / calls if calls else None
        out["env_ms_per_step"] = 1000.0 * sum(e.env_time_s for e in done) / steps if steps else None
        return out

    def to_jsonl(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "a") as handle:
            for episode in self.episodes:
                handle.write(json.dumps(episode.to_dict()) + "\n")


def evaluate(
    env: SurgEnv,
    policy: Policy,
    *,
    episodes: int = 10,
    seeds: Optional[Iterable[int]] = None,
    base_seed: int = 0,
    max_steps: Optional[int] = None,
    n_action_steps: Optional[int] = None,
    record_dir: Optional[str] = None,
    record_episodes: int = 0,
    camera: Optional[str] = None,
    policy_name: Optional[str] = None,
    stop_on_error: bool = True,
    on_episode: Optional[Callable[[EpisodeResult], None]] = None,
) -> EvalReport:
    """Run ``episodes`` episodes with seeds ``base_seed, base_seed + 1, ...``.

    Using the same seeds for every policy makes the comparison paired, which
    is what :func:`surgkit.eval.stats.mcnemar_exact` and
    :func:`~surgkit.eval.stats.paired_bootstrap` need.

    With ``record_dir``, the first ``record_episodes`` episodes are saved there
    (trajectory and video).  With ``stop_on_error=False`` an episode that
    raises is recorded with its error and the evaluation continues.
    """
    seed_list = list(seeds) if seeds is not None else [base_seed + i for i in range(episodes)]
    policy.bind(env)
    results: List[EpisodeResult] = []
    for index, seed in enumerate(seed_list):
        recorder = Recorder(camera=camera) if record_dir and index < record_episodes else None
        try:
            result = rollout(
                env,
                policy,
                seed=seed,
                max_steps=max_steps,
                n_action_steps=n_action_steps,
                recorder=recorder,
                policy_name=policy_name,
            )
        except Exception as exc:
            if stop_on_error:
                raise
            result = EpisodeResult(
                env_id=env.spec.id,
                policy=policy_name or getattr(policy, "name", "") or type(policy).__name__,
                seed=seed,
                success=None,
                success_ever=None,
                episode_return=0.0,
                length=0,
                terminated=False,
                truncated=False,
                error="{}: {}\n{}".format(type(exc).__name__, exc, traceback.format_exc()),
            )
        if recorder is not None and result.error is None:
            stem = os.path.join(
                record_dir, "{}_{}_seed{}".format(_slug(env.spec.id), _slug(result.policy), seed)
            )
            recorder.save(stem, fps=env.spec.control_hz or 20.0)
        results.append(result)
        if on_episode is not None:
            on_episode(result)
    return EvalReport(results)


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in text)
