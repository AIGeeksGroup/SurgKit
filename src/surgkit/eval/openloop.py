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
* Always include reference rows: ``zero`` (predict no motion) and the mean
  action (:func:`mean_action_policy`).  An error is only informative relative
  to those.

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
from typing import Any, Callable, Dict, List, Optional, Sequence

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
    #: Mean absolute error by how many steps ahead the action was predicted.
    horizon: List[float] = field(default_factory=list)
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


def evaluate_open_loop(
    policy: Policy,
    dataset: Dataset,
    *,
    stride: int = 1,
    horizon: Optional[int] = None,
    episodes: Optional[Sequence[int]] = None,
    policy_name: Optional[str] = None,
    stop_on_error: bool = True,
    on_episode: Optional[Callable[[OpenLoopEpisode], None]] = None,
) -> OpenLoopReport:
    """Query ``policy`` along every episode of ``dataset`` and score its actions.

    ``stride`` is the number of steps between queries; for a policy that
    predicts chunks, set it to the number of actions you would execute per
    query.  ``horizon`` caps how much of each predicted chunk is scored
    (default: all of it).  ``episodes`` selects episodes by position.
    """
    if stride < 1:
        raise ValueError("stride must be at least 1")
    if horizon is not None and horizon < 1:
        raise ValueError("horizon must be at least 1 (or None to score whole chunks)")
    name = policy_name or getattr(policy, "name", "") or type(policy).__name__
    policy.bind_spec(dataset.spec)
    chosen = range(len(dataset)) if episodes is None else episodes
    results: List[OpenLoopEpisode] = []
    for i in chosen:
        episode = None
        try:
            episode = dataset[i]
            result = _score_episode(policy, episode, dataset, name, stride, horizon)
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
    queries = 0
    spent = 0.0
    for t in range(0, length, stride):
        obs = episode.obs(t)
        tick = time.perf_counter()
        predicted = np.asarray(policy.act(obs), dtype=np.float64)
        spent += time.perf_counter() - tick
        queries += 1
        if predicted.ndim == 1:
            predicted = predicted[None, :]
        if predicted.ndim != 2 or predicted.shape[1] != spec.dim or predicted.shape[0] == 0:
            raise ValueError(
                "policy {!r} returned actions of shape {}, but {} records ({},) actions".format(
                    name, predicted.shape, dataset.name, spec.dim
                )
            )
        steps = min(len(predicted), length - t, len(predicted) if horizon is None else horizon)
        diff = predicted[:steps] - recorded[t : t + steps]
        abs_sum += np.abs(diff).sum(axis=0)
        sq_sum += float((diff ** 2).sum())
        pairs += steps
        for k in range(steps):
            if len(ahead_sum) <= k:
                ahead_sum.append(0.0)
                ahead_count.append(0)
            ahead_sum[k] += float(np.abs(diff[k]).mean())
            ahead_count[k] += 1
            a, b = predicted[k], recorded[t + k]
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
        result.horizon = [s / n for s, n in zip(ahead_sum, ahead_count)]
    return result
