"""Run a grid of environments x policies x perturbations from one config file.

A benchmark is described in TOML::

    [benchmark]
    name = "smoke"
    output = "runs/smoke"        # results.jsonl and summary files go here
    episodes = 20                # per cell
    base_seed = 0                # episode i of every cell uses seed base_seed + i

    [[env]]
    id = "toy/Reach-v0"

    [[policy]]
    name = "random"              # label in the tables
    framework = "random"         # a name known to surgkit.load
    # kwargs = { seed = 0 }      # arguments for the framework
    # n_action_steps = 8         # how much of each action chunk to execute

    [[perturbation]]             # optional; the default is one unperturbed condition
    name = "clean"
    [[perturbation]]
    name = "noise-20"
    wrappers = [ { type = "image_noise", sigma = 20.0 } ]

Each (env, policy, perturbation) triple is a *cell*.  Results are appended to
``results.jsonl`` one episode at a time, and a rerun skips the episodes that
are already there, so an interrupted benchmark resumes where it stopped and a
finished one can be extended by raising ``episodes``.  ``--shard i/n`` runs
every n-th cell, for spreading a benchmark over machines that share the output
directory.
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .. import api
from ..config import load_toml
from ..errors import SurgKitError
from ..wrappers import apply_wrappers
from . import stats
from .runner import EpisodeResult, EvalReport, evaluate


@dataclass
class EnvCase:
    id: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    max_steps: Optional[int] = None
    name: Optional[str] = None

    @property
    def label(self) -> str:
        return self.name or self.id


@dataclass
class PolicyCase:
    name: str
    framework: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    n_action_steps: Optional[int] = None


@dataclass
class Perturbation:
    name: str = "clean"
    wrappers: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class BenchmarkConfig:
    name: str
    output: str
    episodes: int
    base_seed: int
    envs: List[EnvCase]
    policies: List[PolicyCase]
    perturbations: List[Perturbation]
    record_episodes: int = 0
    stop_on_error: bool = False

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkConfig":
        head = dict(data.get("benchmark", {}))
        envs = [EnvCase(**e) for e in data.get("env", [])]
        policies = [PolicyCase(**p) for p in data.get("policy", [])]
        perturbations = [Perturbation(**p) for p in data.get("perturbation", [])] or [Perturbation()]
        if not envs:
            raise SurgKitError("the benchmark config lists no [[env]]")
        if not policies:
            raise SurgKitError("the benchmark config lists no [[policy]]")
        for label, items in (
            ("env", [e.label for e in envs]),
            ("policy", [p.name for p in policies]),
            ("perturbation", [p.name for p in perturbations]),
        ):
            if len(set(items)) != len(items):
                raise SurgKitError("{} names must be unique, got {}".format(label, items))
        name = str(head.get("name", "benchmark"))
        return cls(
            name=name,
            output=str(head.get("output", os.path.join("runs", name))),
            episodes=int(head.get("episodes", 10)),
            base_seed=int(head.get("base_seed", 0)),
            envs=envs,
            policies=policies,
            perturbations=perturbations,
            record_episodes=int(head.get("record_episodes", 0)),
            stop_on_error=bool(head.get("stop_on_error", False)),
        )

    @classmethod
    def from_file(cls, path: str) -> "BenchmarkConfig":
        return cls.from_dict(load_toml(Path(path)))

    def cells(self) -> List[Tuple[EnvCase, PolicyCase, Perturbation]]:
        return [(e, p, x) for e in self.envs for x in self.perturbations for p in self.policies]

    def to_dict(self) -> Dict[str, Any]:
        """The grid as plain data, as stored in ``benchmark.json``."""
        return {
            "benchmark": {
                "name": self.name,
                "episodes": self.episodes,
                "base_seed": self.base_seed,
                "record_episodes": self.record_episodes,
                "stop_on_error": self.stop_on_error,
            },
            "env": [asdict(e) for e in self.envs],
            "policy": [asdict(p) for p in self.policies],
            "perturbation": [asdict(x) for x in self.perturbations],
            "cells": [_key(e.label, p.name, x.name) for e, p, x in self.cells()],
        }


def _key(env: str, policy: str, perturbation: str) -> str:
    return "{} | {} | {}".format(env, policy, perturbation)


def read_results(path: str) -> List[Dict[str, Any]]:
    """All episode records of a ``results.jsonl``; a torn last line is ignored."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue  # the process was killed mid-write; the episode will be rerun
    return rows


def _end_with_newline(path: str) -> None:
    """Terminate a torn last line, so that the next record starts on its own line."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as handle:
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) != b"\n":
            handle.write(b"\n")


def run_benchmark(
    config: BenchmarkConfig,
    *,
    shard: Tuple[int, int] = (0, 1),
    log: Callable[[str], None] = print,
) -> str:
    """Run every cell of ``config`` that is not finished and return the output directory."""
    index, count = shard
    if count < 1 or not 0 <= index < count:
        raise ValueError("shard must be i/n with 0 <= i < n")
    os.makedirs(config.output, exist_ok=True)
    _write_grid(config)
    results_path = os.path.join(config.output, "results.jsonl")
    _end_with_newline(results_path)
    done: Dict[str, set] = {}
    for row in read_results(results_path):
        if row.get("error") is None:
            done.setdefault(row["cell"], set()).add(row["seed"])
    seeds = [config.base_seed + i for i in range(config.episodes)]

    cells = [c for i, c in enumerate(config.cells()) if i % count == index]
    # Group by (env, perturbation) so each simulator is started once and every
    # policy runs in it, instead of once per cell.
    groups: Dict[Tuple[str, str], List[Tuple[EnvCase, PolicyCase, Perturbation]]] = {}
    for cell in cells:
        groups.setdefault((cell[0].label, cell[2].name), []).append(cell)

    for (env_label, perturbation_name), group in groups.items():
        todo = []
        for env_case, policy_case, perturbation in group:
            key = _key(env_case.label, policy_case.name, perturbation.name)
            missing = [s for s in seeds if s not in done.get(key, set())]
            if missing:
                todo.append((policy_case, key, missing))
        if not todo:
            log("[skip] {} | {}: all episodes present".format(env_label, perturbation_name))
            continue
        env_case, _, perturbation = group[0]
        log("[env ] {} | {}".format(env_label, perturbation_name))
        env = None
        try:
            env = api.make(env_case.id, **env_case.kwargs)
            env = apply_wrappers(env, perturbation.wrappers)
            for policy_case, key, missing in todo:
                _run_cell(
                    config, env, env_case, policy_case, perturbation, key, missing, results_path, log
                )
        except Exception as exc:
            if config.stop_on_error:
                raise
            log("[fail] {} | {}: {}: {}".format(env_label, perturbation_name, type(exc).__name__, exc))
        finally:
            if env is not None:
                env.close()

    write_summary(config.output)
    return config.output


def _run_cell(
    config: BenchmarkConfig,
    env: Any,
    env_case: EnvCase,
    policy_case: PolicyCase,
    perturbation: Perturbation,
    key: str,
    seeds: Sequence[int],
    results_path: str,
    log: Callable[[str], None],
) -> None:
    started = time.perf_counter()
    try:
        policy = api.load(policy_case.framework, **policy_case.kwargs)
        if getattr(policy, "role", None) != "policy":
            role = getattr(policy, "role", None) or type(policy).__name__
            policy.close()
            raise SurgKitError(
                "framework {!r} is a {}, not a policy; a benchmark [[policy]] must name a "
                "policy framework".format(policy_case.framework, role)
            )
    except Exception as exc:
        if config.stop_on_error:
            raise
        log("[fail] {}: cannot load policy: {}: {}".format(key, type(exc).__name__, exc))
        return
    def write(result: EpisodeResult) -> None:
        row = result.to_dict()
        row.update(
            cell=key, env=env_case.label, perturbation=perturbation.name, benchmark=config.name
        )
        with open(results_path, "a") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()

    try:
        report = evaluate(
            env,
            policy,
            seeds=seeds,
            max_steps=env_case.max_steps,
            n_action_steps=policy_case.n_action_steps,
            record_dir=os.path.join(config.output, "episodes") if config.record_episodes else None,
            record_episodes=config.record_episodes,
            policy_name=policy_case.name,
            stop_on_error=config.stop_on_error,
            on_episode=write,
        )
    finally:
        policy.close()
    summary = report.summary()
    rate = summary.get("success_rate")
    log(
        "[done] {}: {} episodes, success {} , {} errors, {:.1f} s".format(
            key,
            summary["episodes"],
            "n/a" if rate is None else "{:.1%}".format(rate),
            summary["errors"],
            time.perf_counter() - started,
        )
    )


def _write_grid(config: BenchmarkConfig) -> None:
    """Store the resolved grid as ``benchmark.json`` (atomically: shards run concurrently)."""
    from .. import __version__

    data = config.to_dict()
    data["surgkit_version"] = __version__
    path = os.path.join(config.output, "benchmark.json")
    scratch = "{}.{}.tmp".format(path, os.getpid())
    with open(scratch, "w") as handle:
        json.dump(data, handle, indent=2)
    os.replace(scratch, path)


def _grid_order(output: str) -> List[str]:
    """Cell keys in the order the config lists them; empty if no grid was stored."""
    try:
        with open(os.path.join(output, "benchmark.json")) as handle:
            return [str(c) for c in json.load(handle).get("cells", [])]
    except (OSError, ValueError):
        return []


def summarize_results(
    rows: Sequence[Dict[str, Any]],
    confidence: float = 0.95,
    order: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """One summary row per cell.

    Cells listed in ``order`` come first, in that order; the others follow in
    order of first appearance (which, with shards, is arrival order).  If an
    episode was run more than once (a failed attempt followed by a successful
    rerun), the last record wins.
    """
    latest: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    seen: List[str] = []
    for row in rows:
        if row["cell"] not in seen:
            seen.append(row["cell"])
        latest[(row["cell"], row["seed"])] = row
    rank = {cell: i for i, cell in enumerate(order)}
    ordered = sorted(seen, key=lambda cell: (rank.get(cell, len(rank)), seen.index(cell)))
    table = []
    for cell in ordered:
        records = [r for (c, _), r in latest.items() if c == cell]
        episodes = [EpisodeResult.from_dict(r) for r in records]
        first = records[0]
        summary = EvalReport(episodes).summary(confidence)
        entry = {
            "env": first["env"],
            "perturbation": first["perturbation"],
            "policy": first["policy"],
            "episodes": summary["episodes"],
            "errors": summary["errors"],
            "success_rate": summary["success_rate"],
            "success_low": (summary.get("success_ci") or [None, None])[0],
            "success_high": (summary.get("success_ci") or [None, None])[1],
            "return_mean": summary["return"]["mean"],
            "length_mean": summary["length"]["mean"],
            "policy_ms_per_call": summary["policy_ms_per_call"],
            "env_ms_per_step": summary["env_ms_per_step"],
        }
        for name, value in summary["metrics"].items():
            entry["metric." + name] = value["mean"]
        table.append(entry)
    return table


def compare_policies(
    rows: Sequence[Dict[str, Any]], a: str, b: str, order: Sequence[str] = ()
) -> List[Dict[str, Any]]:
    """Paired comparison of policies ``a`` and ``b`` in every (env, perturbation).

    Uses the episodes both policies completed with a success flag, matched by
    seed.  P-values are Holm-adjusted over the conditions compared.  ``order``
    is a list of cell keys that fixes the order of the conditions.
    """
    rank = {cell: i for i, cell in enumerate(order)}
    rows = sorted(rows, key=lambda row: rank.get(row["cell"], len(rank)))  # stable
    by: Dict[Tuple[str, str], Dict[str, Dict[Any, bool]]] = {}
    for row in rows:
        if row.get("error") is not None or row.get("success") is None:
            continue
        if row["policy"] not in (a, b):
            continue
        slot = by.setdefault((row["env"], row["perturbation"]), {a: {}, b: {}})
        slot[row["policy"]][row["seed"]] = bool(row["success"])
    out = []
    for (env, perturbation), slot in by.items():
        shared = sorted(set(slot[a]) & set(slot[b]), key=str)
        if not shared:
            continue
        xa = [slot[a][s] for s in shared]
        xb = [slot[b][s] for s in shared]
        test = stats.mcnemar_exact(xa, xb)
        out.append(
            {
                "env": env,
                "perturbation": perturbation,
                "n": len(shared),
                "rate_a": sum(xa) / len(shared),
                "rate_b": sum(xb) / len(shared),
                "a_only": test["a_only"],
                "b_only": test["b_only"],
                "p_value": test["p_value"],
            }
        )
    for row, adjusted in zip(out, stats.holm([r["p_value"] for r in out])):
        row["p_holm"] = adjusted
    return out


def _fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return "{:.3g}".format(value)
    return str(value)


def format_table(table: Sequence[Dict[str, Any]]) -> str:
    """The summary as a Markdown table, success shown as ``rate [low, high]``."""
    if not table:
        return "(no results)\n"
    metric_names = sorted({k for row in table for k in row if k.startswith("metric.")})
    header = ["env", "perturbation", "policy", "n", "errors", "success [95% CI]", "return", "steps"]
    header += [m[len("metric."):] for m in metric_names] + ["policy ms/call"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in table:
        if row["success_rate"] is None:
            success = "–"
        else:
            success = "{:.1%} [{:.1%}, {:.1%}]".format(
                row["success_rate"], row["success_low"], row["success_high"]
            )
        cells = [
            row["env"],
            row["perturbation"],
            row["policy"],
            str(row["episodes"]),
            str(row["errors"]),
            success,
            _fmt(row["return_mean"]),
            _fmt(row["length_mean"]),
        ]
        cells += [_fmt(row.get(m)) for m in metric_names] + [_fmt(row["policy_ms_per_call"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_summary(output: str) -> List[Dict[str, Any]]:
    """Recompute ``summary.md`` and ``summary.csv`` from ``results.jsonl``."""
    table = summarize_results(
        read_results(os.path.join(output, "results.jsonl")), order=_grid_order(output)
    )
    with open(os.path.join(output, "summary.md"), "w") as handle:
        handle.write(format_table(table))
    columns: List[str] = []
    for row in table:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(os.path.join(output, "summary.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)
    return table


def parse_shard(text: str) -> Tuple[int, int]:
    """``"i/n"`` -> ``(i, n)``."""
    try:
        index, count = text.split("/")
        return int(index), int(count)
    except ValueError:
        raise ValueError("a shard has the form i/n, for example 0/4; got {!r}".format(text)) from None
