"""Open-loop evaluation: compare a policy's actions with recorded ones.

The policy is shown the observations of a recorded episode, one query every
``stride`` steps, and each predicted action (or chunk of future actions) is
compared with what was actually done at those steps.  Nothing is executed, so
this works on real-robot recordings and needs no simulator.

What the numbers mean, and do not mean:

* A low error says the policy imitates the recorded behaviour on states the
  recorded behaviour visited.  It says nothing about recovery from the
  policy's own mistakes, which only a closed-loop run (:func:`surgkit.evaluate`)
  can show.  Report both where both are possible.
* Errors are in the units of the recorded actions.  They are comparable
  between policies on the same dataset, not between datasets.
* Always include reference rows: ``zero``, the mean action
  (:func:`mean_action_policy`) and, where actions are absolute targets, "stay
  where you are" (:func:`hold_policy`).  An error is only informative relative
  to those.  Give ``horizon`` when a policy predicts chunks: a reference's
  single action is then held over the same steps the chunk is scored on.
* The plain error averages every number of the action vector, whatever it
  is.  Where an action mixes positions, rotations and a gripper, give
  ``metrics`` to get each in its own unit.

Episodes are the unit of analysis: every metric is averaged within an episode
first, and intervals are bootstrapped over episodes, because steps within an
episode are not independent.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..data import Dataset, Episode
from ..frameworks.base import Policy
from ..frameworks.baselines import FunctionPolicy
from . import stats


@dataclass
class OpenLoopEpisode:
    """Open-loop errors of one policy on one recorded episode."""

    dataset: str
    policy: str
    index: int
    queries: int = 0
    #: Number of (step, action) pairs compared.
    steps: int = 0
    mae: Optional[float] = None
    rmse: Optional[float] = None
    #: Mean cosine similarity between predicted and recorded action vectors.
    cosine: Optional[float] = None
    #: Mean absolute error per named action field.
    fields: Dict[str, float] = field(default_factory=dict)
    #: Mean absolute error by position in the predicted chunk.
    horizon: List[float] = field(default_factory=list)
    #: The metrics asked for with ``metrics=``, in their own units.
    metrics: Dict[str, float] = field(default_factory=dict)
    #: The same by position in the predicted chunk.
    metrics_horizon: Dict[str, List[float]] = field(default_factory=dict)
    policy_time_s: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OpenLoopReport:
    episodes: List[OpenLoopEpisode]

    @property
    def completed(self) -> List[OpenLoopEpisode]:
        return [e for e in self.episodes if e.error is None and e.steps > 0]

    def summary(self, confidence: float = 0.95) -> Dict[str, Any]:
        """Means over episodes with bootstrap intervals; failed episodes are counted apart."""
        done = self.completed
        out: Dict[str, Any] = {
            "dataset": self.episodes[0].dataset if self.episodes else "",
            "policy": self.episodes[0].policy if self.episodes else "",
            "episodes": len(done),
            "errors": len(self.episodes) - len(done),
            "queries": sum(e.queries for e in done),
        }
        for name in ("mae", "rmse", "cosine"):
            values = [getattr(e, name) for e in done if getattr(e, name) is not None]
            out[name] = stats.summarize(values, confidence=confidence) if values else None
        names = sorted({name for e in done for name in e.fields})
        out["fields"] = {
            name: float(np.mean([e.fields[name] for e in done if name in e.fields])) for name in names
        }
        depth = max((len(e.horizon) for e in done), default=0)
        out["horizon"] = [
            float(np.mean([e.horizon[k] for e in done if len(e.horizon) > k])) for k in range(depth)
        ]
        out["metrics"] = {
            name: stats.summarize([e.metrics[name] for e in done if name in e.metrics], confidence=confidence)
            for name in sorted({name for e in done for name in e.metrics})
        }
        out["metrics_horizon"] = {
            name: [
                float(np.mean([e.metrics_horizon[name][k] for e in done if len(e.metrics_horizon.get(name, ())) > k]))
                for k in range(max(len(e.metrics_horizon.get(name, ())) for e in done))
            ]
            for name in out["metrics"]
        }
        queries = out["queries"]
        out["policy_ms_per_call"] = (
            1000.0 * sum(e.policy_time_s for e in done) / queries if queries else None
        )
        return out

    def to_jsonl(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a") as handle:
            for episode in self.episodes:
                handle.write(json.dumps(episode.to_dict()) + "\n")


def mean_action_policy(dataset: Dataset, episodes: Optional[int] = None) -> Policy:
    """A policy that always outputs the dataset's mean action: the reference to beat.

    Fit it on other episodes than the ones you evaluate on if the comparison
    should be strict (``episodes`` limits the fit to the first so many).
    """
    mean = dataset.mean_action(episodes)
    policy = FunctionPolicy(lambda obs: mean)
    policy.name = "mean-action"
    return policy


def hold_policy(state: Any = "state") -> Policy:
    """A policy that outputs the current state as the action: "stay where you are".

    The reference to beat where recorded actions are absolute targets in the
    layout of a recorded state, as in many Open-H sub-datasets.  ``state`` is
    the name of that state, or a list of names to concatenate.
    """
    names = [state] if isinstance(state, str) else list(state)

    def act(obs: Dict[str, Any]) -> np.ndarray:
        missing = [name for name in names if name not in obs["state"]]
        if missing:
            raise KeyError(
                "hold: the observation has no state {} (it has {})".format(missing, sorted(obs["state"]))
            )
        return np.concatenate([np.asarray(obs["state"][name], dtype=np.float32).reshape(-1) for name in names])

    policy = FunctionPolicy(act)
    policy.name = "hold"
    return policy


#: What ``metrics=`` can compute over a slice of the action vector.
METRIC_KINDS = ("position", "quaternion", "scalar")


def _metric(kind: str, predicted: np.ndarray, recorded: np.ndarray) -> np.ndarray:
    """One value per compared action, in the metric's own unit."""
    if kind == "position":  # straight-line distance, in the unit of the positions
        return np.linalg.norm(predicted - recorded, axis=1)
    if kind == "quaternion":  # angle between the two orientations, in degrees
        norms = np.linalg.norm(predicted, axis=1) * np.linalg.norm(recorded, axis=1)
        dots = np.abs((predicted * recorded).sum(axis=1)) / np.maximum(norms, 1e-12)
        return np.degrees(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))
    return np.abs(predicted - recorded).mean(axis=1)


def _check_metrics(metrics: Optional[Mapping[str, Sequence[Any]]], dim: int) -> Dict[str, Any]:
    out = {}
    for name, value in (metrics or {}).items():
        try:
            kind, start, stop = value
            start, stop = int(start), int(stop)
        except (TypeError, ValueError):
            raise ValueError("metric {!r} must be [kind, start, stop], got {!r}".format(name, value)) from None
        if kind not in METRIC_KINDS:
            raise ValueError("metric {!r}: unknown kind {!r}; choose from {}".format(name, kind, METRIC_KINDS))
        if not 0 <= start < stop <= dim or (kind == "quaternion" and stop - start != 4):
            raise ValueError(
                "metric {!r}: [{}, {}) is not a valid {} slice of a {}-dimensional action".format(
                    name, start, stop, kind, dim
                )
            )
        out[name] = (kind, start, stop)
    return out


def evaluate_open_loop(
    policy: Policy,
    dataset: Dataset,
    *,
    stride: int = 1,
    horizon: Optional[int] = None,
    metrics: Optional[Mapping[str, Sequence[Any]]] = None,
    offsets: Optional[Sequence[int]] = None,
    episodes: Optional[Sequence[int]] = None,
    policy_name: Optional[str] = None,
    stop_on_error: bool = True,
    on_episode: Optional[Callable[[OpenLoopEpisode], None]] = None,
) -> OpenLoopReport:
    """Query ``policy`` along every episode of ``dataset`` and score its actions.

    ``stride`` is the number of steps between queries; for a policy that
    predicts chunks, set it to the number of actions you would execute per
    query.  ``horizon`` caps how much of each predicted chunk is scored
    (default: all of it); with a horizon, a policy that returns a single
    action is scored as holding it for that many steps, which makes one-action
    references comparable with a chunk policy.  ``episodes`` selects episodes
    by position.

    ``metrics`` adds errors in physical units over slices of the action:
    ``{name: [kind, start, stop]}`` with kind ``"position"`` (distance),
    ``"quaternion"`` (angle in degrees; the sign and the component order of
    the quaternion do not matter) or ``"scalar"`` (mean absolute error).

    ``offsets[k]`` is how many steps after the observation the ``k``-th action
    of a chunk applies.  The default is the policy's own ``action_offsets``
    if it has any, else 0, 1, 2, ...; pass a model's offsets when scoring its
    references, so that all are compared on the same steps.
    """
    if stride < 1:
        raise ValueError("stride must be at least 1")
    if horizon is not None and horizon < 1:
        raise ValueError("horizon must be at least 1 (or None to score whole chunks)")
    name = policy_name or getattr(policy, "name", "") or type(policy).__name__
    checked = _check_metrics(metrics, dataset.spec.action.dim)
    if offsets is None:
        offsets = getattr(policy, "action_offsets", None)
    ahead = None if offsets is None else np.asarray(list(offsets), dtype=int)
    if ahead is not None and (ahead.ndim != 1 or (ahead < 0).any()):
        raise ValueError("offsets must be a list of non-negative step counts")
    policy.bind_spec(dataset.spec)
    chosen = range(len(dataset)) if episodes is None else episodes
    results: List[OpenLoopEpisode] = []
    for i in chosen:
        episode = None
        try:
            episode = dataset[i]
            result = _score_episode(policy, episode, dataset, name, stride, horizon, checked, ahead)
        except Exception as exc:
            if stop_on_error:
                raise
            result = OpenLoopEpisode(
                dataset=dataset.name,
                policy=name,
                index=int(i) if episode is None else episode.index,
                error="{}: {}\n{}".format(type(exc).__name__, exc, traceback.format_exc()),
            )
        if episode is not None:
            episode.release()
        results.append(result)
        if on_episode is not None:
            on_episode(result)
    return OpenLoopReport(results)


def _score_episode(
    policy: Policy,
    episode: Episode,
    dataset: Dataset,
    name: str,
    stride: int,
    horizon: Optional[int],
    metrics: Mapping[str, Any],
    offsets: Optional[np.ndarray],
) -> OpenLoopEpisode:
    spec = dataset.spec.action
    recorded = np.asarray(episode.actions, dtype=np.float64)
    length = len(recorded)
    policy.reset()
    abs_sum = np.zeros(spec.dim)
    sq_sum = 0.0
    pairs = 0
    cosines: List[float] = []
    ahead_sum: List[float] = []
    ahead_count: List[int] = []
    metric_sum: Dict[str, List[float]] = {name: [] for name in metrics}
    queries = 0
    spent = 0.0
    for t in range(0, length, stride):
        obs = episode.obs(t)
        tick = time.perf_counter()
        predicted = np.asarray(policy.act(obs), dtype=np.float64)
        spent += time.perf_counter() - tick
        queries += 1
        if predicted.ndim == 1:  # one action: hold it over the scored horizon
            predicted = np.repeat(predicted[None, :], horizon or 1, axis=0)
        if predicted.ndim != 2 or predicted.shape[1] != spec.dim or predicted.shape[0] == 0:
            raise ValueError(
                "policy {!r} returned actions of shape {}, but {} records ({},) actions".format(
                    name, predicted.shape, dataset.name, spec.dim
                )
            )
        if horizon is not None:
            predicted = predicted[:horizon]
        # Position k of the chunk is compared with the action recorded at `when[k]`.
        if offsets is not None and len(offsets) >= len(predicted):
            when = t + offsets[: len(predicted)]
        else:
            when = t + np.arange(len(predicted))
        inside = np.flatnonzero(when < length)
        steps = len(inside)
        diff = predicted[inside] - recorded[when[inside]]
        abs_sum += np.abs(diff).sum(axis=0)
        sq_sum += float((diff ** 2).sum())
        pairs += steps
        values = {
            name: _metric(kind, predicted[inside, start:stop], recorded[when[inside], start:stop])
            for name, (kind, start, stop) in metrics.items()
        }
        for row, k in enumerate(inside):
            while len(ahead_sum) <= k:
                ahead_sum.append(0.0)
                ahead_count.append(0)
                for sums in metric_sum.values():
                    sums.append(0.0)
            ahead_sum[k] += float(np.abs(diff[row]).mean())
            ahead_count[k] += 1
            for metric, sums in metric_sum.items():
                sums[k] += float(values[metric][row])
            a, b = predicted[k], recorded[when[k]]
            norms = float(np.linalg.norm(a) * np.linalg.norm(b))
            if norms > 1e-12:
                cosines.append(float(a @ b) / norms)
    result = OpenLoopEpisode(
        dataset=dataset.name,
        policy=name,
        index=episode.index,
        queries=queries,
        steps=pairs,
        policy_time_s=spent,
    )
    if pairs:
        per_dim = abs_sum / pairs
        result.mae = float(per_dim.mean())
        result.rmse = float(np.sqrt(sq_sum / (pairs * spec.dim)))
        result.cosine = float(np.mean(cosines)) if cosines else None
        result.fields = {f.name: float(per_dim[f.start : f.stop].mean()) for f in spec.fields}
        result.horizon = [s / n for s, n in zip(ahead_sum, ahead_count) if n]
        for metric, sums in metric_sum.items():
            result.metrics[metric] = float(sum(sums) / pairs)
            result.metrics_horizon[metric] = [s / n for s, n in zip(sums, ahead_count) if n]
    return result
