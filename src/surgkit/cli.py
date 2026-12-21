"""The ``surgkit`` command."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional


def _json_object(text: str) -> Dict[str, Any]:
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("not valid JSON: {}".format(exc)) from None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object such as '{\"images\": false}'")
    return value


def _table(rows: List[List[str]], header: List[str]) -> str:
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(header, widths)).rstrip()]
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append("  ".join(str(c).ljust(w) for c, w in zip(row, widths)).rstrip())
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="surgkit",
        description="One interface to surgical-robot simulators and foundation-model frameworks.",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("list", help="list simulators, frameworks, tasks or models")
    p.add_argument(
        "what", choices=("simulators", "frameworks", "tasks", "models"), nargs="?", default="simulators"
    )
    p.add_argument("--simulator", help="only tasks of this simulator")
    p.add_argument("--task", help="only models whose task contains this text (e.g. segmentation)")
    p.add_argument("--status", choices=("verified", "adapter", "upstream"), help="only models with this support level")
    p.add_argument("--json", action="store_true", help="print as JSON")

    p = sub.add_parser("model", help="show everything SurgKit knows about one catalogued model")
    p.add_argument("model", help="Hugging Face id or name, e.g. nvidia/NV-Segment-CT")

    p = sub.add_parser("download", help="fetch a model's weights from Hugging Face")
    p.add_argument("model", help="a catalogued model, or any Hugging Face repository id")
    p.add_argument("--root", metavar="DIR", help="models directory (default: $SURGKIT_MODELS or ~/.cache/surgkit/models)")
    p.add_argument("--include", action="append", metavar="GLOB", help="only files matching this pattern; repeatable")

    p = sub.add_parser("open-h", help="browse and fetch the Open-H-Embodiment dataset")
    oh = p.add_subparsers(dest="open_h_command")
    q = oh.add_parser("list", help="list sub-datasets (no download)")
    q.add_argument("query", nargs="?", default="", help="text the path must contain")
    q.add_argument("--category", choices=("Surgical", "Ultrasound", "Endoscopy"))
    q.add_argument("--robot", help="text the robot type must contain")
    q.add_argument("--json", action="store_true")
    q = oh.add_parser("info", help="show one sub-dataset's cameras, actions and size")
    q.add_argument("path")
    q = oh.add_parser("download", help="fetch the metadata and a few episodes of one sub-dataset")
    q.add_argument("path")
    q.add_argument("--dest", required=True, metavar="DIR")
    q.add_argument("--episodes", type=int, default=1, help="how many episodes, from the first (default 1)")
    q.add_argument("--camera", action="append", help="only this camera feature; repeatable")

    p = sub.add_parser("predict", help="run a perception model on an image or volume file")
    p.add_argument("model", help="framework name or model id, e.g. nvidia/NV-Segment-CT")
    p.add_argument("image", help="image or volume file")
    p.add_argument("--kwargs", type=_json_object, default={}, metavar="JSON", help='e.g. \'{"labels": ["spleen"]}\'')
    p.add_argument("--load-kwargs", type=_json_object, default={}, metavar="JSON")
    p.add_argument("--out", metavar="FILE", help="save the arrays to this .npz file")

    p = sub.add_parser("ask", help="ask a vision-language model a question about an image or volume file")
    p.add_argument("model", help="framework name or model id, e.g. nvidia/NV-Reason-CT")
    p.add_argument("image")
    p.add_argument("question")
    p.add_argument("--kwargs", type=_json_object, default={}, metavar="JSON", help='e.g. \'{"region": "abdomen"}\'')
    p.add_argument("--load-kwargs", type=_json_object, default={}, metavar="JSON")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("agent", help="give a task in words to an agent (pi, biomni)")
    p.add_argument("agent", help="framework name: pi or biomni")
    p.add_argument("task")
    p.add_argument("--load-kwargs", type=_json_object, default={}, metavar="JSON", help='e.g. \'{"model": "sonnet"}\'')
    p.add_argument("--kwargs", type=_json_object, default={}, metavar="JSON")
    p.add_argument("--json", action="store_true")

    sub.add_parser("doctor", help="show which backends are usable here and how to enable the rest")

    p = sub.add_parser("info", help="create an environment and print its spec as JSON")
    p.add_argument("env_id")
    p.add_argument("--env-kwargs", type=_json_object, default={}, metavar="JSON")

    p = sub.add_parser("run", help="run a policy in an environment and print a summary")
    p.add_argument("env_id", help="for example surrol/NeedlePick-v0")
    p.add_argument("--policy", default="oracle", help="framework name (default: oracle)")
    p.add_argument("--policy-kwargs", type=_json_object, default={}, metavar="JSON")
    p.add_argument("--env-kwargs", type=_json_object, default={}, metavar="JSON")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0, help="seed of the first episode")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--n-action-steps", type=int, default=None, help="actions executed per policy call")
    p.add_argument("--record", metavar="DIR", help="save trajectories and videos here")
    p.add_argument("--record-episodes", type=int, default=1, help="how many episodes to record")
    p.add_argument("--out", metavar="FILE", help="append per-episode results to this JSONL file")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")

    p = sub.add_parser("collect", help="run a policy in an environment and store the trajectories as a dataset")
    p.add_argument("env_id", help="for example surrol/NeedlePick-v0")
    p.add_argument("--out", required=True, metavar="DIR", help="dataset directory to create")
    p.add_argument("--policy", default="oracle", help="framework name (default: oracle)")
    p.add_argument("--policy-kwargs", type=_json_object, default={}, metavar="JSON")
    p.add_argument("--env-kwargs", type=_json_object, default={}, metavar="JSON")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0, help="seed of the first episode")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--n-action-steps", type=int, default=None, help="actions executed per policy call")
    p.add_argument("--no-images", action="store_true", help="store states and actions only")
    p.add_argument("--only-successful", action="store_true", help="discard episodes that fail")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser(
        "openloop", help="compare policies' actions with the recorded actions of a dataset (no simulator)"
    )
    p.add_argument("dataset", help="a directory written by `surgkit collect`, or a LeRobot dataset")
    p.add_argument(
        "--policy",
        action="append",
        required=True,
        help="a model or framework name, or one of the references zero, random, mean-action, hold; "
        "repeat to compare several on the same episodes",
    )
    p.add_argument(
        "--policy-kwargs", type=_json_object, default={}, metavar="JSON",
        help="arguments for the policies other than the references",
    )
    p.add_argument(
        "--hold-state", default="state", metavar="NAME",
        help="the state that `--policy hold` outputs as its action (default: state)",
    )
    p.add_argument(
        "--metrics", type=_json_object, default={}, metavar="JSON",
        help="errors in physical units over slices of the action: "
        "'{\"position\": [\"position\", 0, 3], \"rotation\": [\"quaternion\", 3, 7]}'",
    )
    p.add_argument("--lerobot", action="store_true", help="the dataset is in LeRobot's v2 layout")
    p.add_argument(
        "--open-h", metavar="ROOT",
        help="the dataset is an Open-H sub-dataset path, downloaded under ROOT with `surgkit open-h download`",
    )
    p.add_argument("--action", default=None, help="LeRobot feature holding the action (default: action)")
    p.add_argument("--stride", type=int, default=1, help="steps between policy queries")
    p.add_argument(
        "--horizon", type=int, default=None,
        help="score at most this much of each chunk, and hold a reference's single action that long",
    )
    p.add_argument("--episodes", type=int, default=None, help="use only the first so many episodes")
    p.add_argument("--out", metavar="FILE", help="append per-episode results to this JSONL file")
    p.add_argument("--json", action="store_true", help="print the summaries as JSON")

    p = sub.add_parser("bench", help="run a benchmark described by a TOML file")
    p.add_argument("config")
    p.add_argument("--shard", default="0/1", metavar="I/N", help="run every N-th cell, starting at I")

    p = sub.add_parser("summary", help="print the summary table of a benchmark output directory")
    p.add_argument("output")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired test between two policies")

    p = sub.add_parser(
        "serve",
        help="serve an environment or framework to other processes (run inside the backend's environment)",
    )
    p.add_argument("--kind", choices=("simulator", "framework"), required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--kwargs-json", default="{}")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    return parser


def _cmd_list(args: argparse.Namespace) -> int:
    import surgkit

    if args.what == "tasks":
        rows = [
            [t.id, t.robot, "yes" if t.cameras else "no", "yes" if t.oracle else "no", t.description]
            for t in surgkit.list_tasks(args.simulator)
        ]
        print(_table(rows, ["id", "robot", "images", "expert", "description"]))
        return 0
    if args.what == "models":
        models = surgkit.list_models(task=args.task, status=args.status)
        if args.json:
            print(json.dumps(models, indent=2))
            return 0
        rows = [
            [
                m["id"],
                m["task"],
                m["status"],
                m["framework"] or "-",
                "{:.1f}".format(m["size_gb"]),
                {True: "yes", False: "NO", None: "?"}[m["commercial"]],
                "yes" if m["local"] else "no",
            ]
            for m in models
        ]
        print(_table(rows, ["model", "task", "support", "adapter", "GB", "commercial", "on disk"]))
        print()
        print("support: verified = adapter run on the released weights; adapter = written, not run on them;")
        print("         upstream = no adapter, use the model's own code.  `surgkit model <id>` shows the details.")
        return 0
    if args.what == "frameworks":
        rows = [[f["name"], f["role"], f["status"], f["summary"]] for f in surgkit.list_frameworks()]
        print(_table(rows, ["name", "role", "status", "summary"]))
        return 0
    rows = [[s["name"], s["status"], s["summary"]] for s in surgkit.list_simulators()]
    print(_table(rows, ["name", "status", "summary"]))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    import platform

    import numpy

    import surgkit
    from surgkit.config import config_path

    path = config_path()
    print("SurgKit {} on Python {} ({})".format(surgkit.__version__, platform.python_version(), sys.executable))
    print("NumPy {}".format(numpy.__version__))
    print("Config file: {} ({})".format(path, "found" if path.is_file() else "not present"))
    print()
    problems = 0
    for kind, items in (("simulators", surgkit.list_simulators()), ("frameworks", surgkit.list_frameworks())):
        print(kind.capitalize())
        for item in items:
            mark = "ok " if item["available"] else "-- "
            print("  {} {:<16} {}".format(mark, item["name"], item["status"]))
            if not item["available"]:
                problems += 1
                print("       {}".format(item["reason"]))
                if item["install"]:
                    print("       install: {}".format(item["install"]))
                print(
                    "       or, if it is installed elsewhere, add to the config file:\n"
                    "         [{}.{}]\n         python = \"/path/to/that/env/bin/python\"".format(kind, item["name"])
                )
        print()
    print(
        "{} backend(s) not reachable from here.".format(problems)
        if problems
        else "Every backend is reachable."
    )
    print("'remote' backends are not started by this check; `surgkit info <env id>` starts one.")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    import surgkit

    with surgkit.make(args.env_id, **args.env_kwargs) as env:
        env.reset(seed=0)  # observation shapes are final only after a reset
        print(json.dumps(env.spec.to_dict(), indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    import surgkit
    from surgkit.eval import evaluate

    env = surgkit.make(args.env_id, **args.env_kwargs)
    try:
        policy = surgkit.load(args.policy, **args.policy_kwargs)
        try:
            report = evaluate(
                env,
                policy,
                episodes=args.episodes,
                base_seed=args.seed,
                max_steps=args.max_steps,
                n_action_steps=args.n_action_steps,
                record_dir=args.record,
                record_episodes=args.record_episodes if args.record else 0,
                policy_name=args.policy,
                on_episode=None if args.json else _print_episode,
            )
        finally:
            policy.close()
    finally:
        env.close()
    if args.out:
        report.to_jsonl(args.out)
    summary = report.summary()
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print()
    if summary["success_rate"] is None:
        print("success: not reported by this simulator")
    else:
        low, high = summary["success_ci"]
        print(
            "success: {:.1%} ({}/{}), 95% CI [{:.1%}, {:.1%}]".format(
                summary["success_rate"], summary["successes"], summary["judged"], low, high
            )
        )
    print("return:  {:.3f} mean".format(summary["return"]["mean"]))
    print("length:  {:.1f} steps mean".format(summary["length"]["mean"]))
    for name, value in summary["metrics"].items():
        print("{}: {:.4g} mean [{:.4g}, {:.4g}]".format(name, value["mean"], value["low"], value["high"]))
    if summary["policy_ms_per_call"] is not None:
        print(
            "timing:  {:.1f} ms per policy call, {:.1f} ms per simulator step".format(
                summary["policy_ms_per_call"], summary["env_ms_per_step"]
            )
        )
    if args.record:
        print("recordings in {}".format(os.path.abspath(args.record)))
    return 0


def _print_episode(result: Any) -> None:
    flag = "?" if result.success is None else ("success" if result.success else "fail")
    print(
        "seed {:<6} {:<8} return {:>8.2f}  steps {:>4}  {:.1f} s".format(
            str(result.seed), flag, result.episode_return, result.length, result.wall_time_s
        ),
        flush=True,
    )


def _cmd_collect(args: argparse.Namespace) -> int:
    import surgkit
    from surgkit import data

    env = surgkit.make(args.env_id, **args.env_kwargs)
    try:
        policy = surgkit.load(args.policy, **args.policy_kwargs)
        try:
            dataset = data.collect(
                env,
                policy,
                args.out,
                episodes=args.episodes,
                base_seed=args.seed,
                images=not args.no_images,
                only_successful=args.only_successful,
                max_steps=args.max_steps,
                n_action_steps=args.n_action_steps,
                policy_name=args.policy,
                overwrite=args.overwrite,
                log=lambda line: print(line, flush=True),
            )
        finally:
            policy.close()
    finally:
        env.close()
    print("{} episodes in {}".format(len(dataset), os.path.abspath(args.out)))
    return 0


_REFERENCE_POLICIES = ("zero", "random", "mean-action", "hold")


def _cmd_openloop(args: argparse.Namespace) -> int:
    import surgkit
    from surgkit import data
    from surgkit.eval.openloop import evaluate_open_loop, hold_policy, mean_action_policy

    if args.stride < 1:
        raise surgkit.SurgKitError("--stride must be at least 1")
    if args.horizon is not None and args.horizon < 1:
        raise surgkit.SurgKitError("--horizon must be at least 1")
    if args.open_h:
        from surgkit import open_h

        dataset = open_h.load(args.dataset, args.open_h, action=args.action)
    elif args.lerobot:
        dataset = data.load_lerobot(args.dataset, action=args.action or "action")
    else:
        dataset = data.load(args.dataset)
    chosen = None if args.episodes is None else range(min(args.episodes, len(dataset)))
    # Models first: a model may say which steps its chunk applies to, and the
    # references are then scored on the same steps.
    order = sorted(range(len(args.policy)), key=lambda i: args.policy[i] in _REFERENCE_POLICIES)
    summaries: List[Any] = [None] * len(args.policy)
    offsets = None
    for position in order:
        name = args.policy[position]
        if name == "mean-action":
            policy = mean_action_policy(dataset)
        elif name == "hold":
            policy = hold_policy(args.hold_state)
        else:
            kwargs = {} if name in _REFERENCE_POLICIES else args.policy_kwargs
            policy = surgkit.load(name, **kwargs)
        try:
            report = evaluate_open_loop(
                policy,
                dataset,
                stride=args.stride,
                horizon=args.horizon,
                metrics=args.metrics,
                offsets=offsets,
                episodes=chosen,
                policy_name=name,
                stop_on_error=False,
            )
            if offsets is None:
                offsets = getattr(policy, "action_offsets", None)
        except ValueError as exc:  # a bad --metrics
            raise surgkit.SurgKitError(str(exc)) from None
        finally:
            policy.close()
        if args.out:
            report.to_jsonl(args.out)
        summaries[position] = report.summary()
    if args.json:
        print(json.dumps(summaries, indent=2))
        return 0

    def interval(value: Any) -> str:
        if not value:
            return "-"
        return "{:.4g} [{:.4g}, {:.4g}]".format(value["mean"], value["low"], value["high"])

    rows = [
        [
            s["policy"],
            str(s["episodes"]),
            str(s["errors"]),
            interval(s["mae"]),
            "-" if not s["rmse"] else "{:.4g}".format(s["rmse"]["mean"]),
            "-" if not s["cosine"] else "{:.3f}".format(s["cosine"]["mean"]),
            "-" if s["policy_ms_per_call"] is None else "{:.3g}".format(s["policy_ms_per_call"]),
        ]
        for s in summaries
    ]
    print("{}: {} episodes, action dim {}".format(dataset.name, len(dataset), dataset.spec.action.dim))
    print(_table(rows, ["policy", "episodes", "errors", "MAE [95% CI]", "RMSE", "cosine", "ms/call"]))
    names = sorted({name for s in summaries for name in s["fields"]})
    if names:
        print()
        print("MAE per action field")
        print(
            _table(
                [[s["policy"]] + ["{:.4g}".format(s["fields"].get(n, float("nan"))) for n in names] for s in summaries],
                ["policy", *names],
            )
        )
    metric_names = sorted({name for s in summaries for name in s["metrics"]})
    if metric_names:
        print()
        print("Error in physical units (position: distance; quaternion: degrees; scalar: mean absolute)")
        print(
            _table(
                [
                    [s["policy"]]
                    + ["-" if n not in s["metrics"] else "{:.4g}".format(s["metrics"][n]["mean"]) for n in metric_names]
                    for s in summaries
                ],
                ["policy", *metric_names],
            )
        )
    depth = max((len(s["horizon"]) for s in summaries), default=0)
    if depth > 1:
        # Every position of a short chunk; a spread of positions of a long one.
        shown = list(range(depth)) if depth <= 8 else sorted({0, 1, 4, 9, 19, 29, 39, 49, 74, 99, depth - 1})
        shown = [k for k in shown if k < depth]
        print()
        print("MAE by position in the predicted chunk (1 = the first action)")
        print(
            _table(
                [
                    [s["policy"]]
                    + ["{:.4g}".format(s["horizon"][k]) if k < len(s["horizon"]) else "-" for k in shown]
                    for s in summaries
                ],
                ["policy", *[str(k + 1) for k in shown]],
            )
        )
    if any(s["errors"] for s in summaries):
        print()
        print("some episodes raised errors; rerun with --out FILE to see them")
    return 0


def _cmd_model(args: argparse.Namespace) -> int:
    from surgkit import models

    item = models.entry(args.model)
    use = {True: "permitted", False: "NOT permitted", None: "see the card"}[item.commercial]
    local = models.local_path(item.id)
    lines = [
        item.id,
        "  " + item.summary,
        "",
        "  task        {}".format(item.task),
        "  support     {}".format(item.status),
        "  adapter     {}".format(
            'surgkit.load("{}")  ->  framework {!r}'.format(item.id, item.framework) if item.framework else "none"
        ),
        "  licence     {} (commercial use {})".format(item.license, use),
        "  size        {:.1f} GB".format(item.size_gb),
        "  hardware    {}".format(item.hardware or "-"),
        "  code        {}".format(item.code or "none published"),
        "  upstream    {}".format(item.run or "-"),
        "  Open-H      {}".format("trained on it" if item.open_h else "no"),
        "  on disk     {}".format(local or "no  (surgkit download {})".format(item.id)),
        "  card        {}".format(item.url),
        "",
        "  " + item.notes,
    ]
    print("\n".join(lines))
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    from surgkit import models

    path = models.download(
        args.model, root=args.root, patterns=args.include, log=lambda line: print(line, flush=True)
    )
    print("done: {}".format(path))
    return 0


def _cmd_open_h(args: argparse.Namespace) -> int:
    from surgkit import open_h

    if args.open_h_command == "list":
        found = open_h.find(args.query, category=args.category, robot=args.robot)
        if args.json:
            print(json.dumps(found, indent=2))
            return 0
        rows = [
            [
                e["path"],
                str(e.get("robot_type") or "-"),
                str(e.get("episodes") or 0),
                "-" if e["hours"] is None else "{:.1f}".format(e["hours"]),
                str(len(e["cameras"])),
                "action" if "action" in e["actions"] else "{} keys".format(len(e["actions"])),
                "yes" if e["readable"] else "NO",
            ]
            for e in found
        ]
        print(_table(rows, ["sub-dataset", "robot", "episodes", "hours", "cameras", "action", "readable"]))
        print()
        print(
            "{} sub-datasets, {} episodes, {:.0f} hours (catalogue of {})".format(
                len(found),
                sum(e.get("episodes") or 0 for e in found),
                sum(e["hours"] or 0 for e in found),
                open_h.snapshot_date(),
            )
        )
        return 0
    if args.open_h_command == "info":
        print(json.dumps(open_h.entry(args.path), indent=2, ensure_ascii=False))
        return 0
    if args.open_h_command == "download":
        directory = open_h.download(
            args.path,
            args.dest,
            episodes=args.episodes,
            cameras=args.camera,
            log=lambda line: print(line, flush=True),
        )
        print("done: {}".format(directory))
        return 0
    print("usage: surgkit open-h {list,info,download} ...", file=sys.stderr)
    return 2


def _cmd_predict(args: argparse.Namespace) -> int:
    import numpy as np

    import surgkit

    model = surgkit.load(args.model, **args.load_kwargs)
    try:
        if model.role != "perception":
            raise surgkit.SurgKitError(
                "{} is a {}, not a perception model".format(args.model, model.role.replace("_", " "))
            )
        result = model.predict(os.path.abspath(args.image), **args.kwargs)
    finally:
        model.close()
    for name, value in result.items():
        array = np.asarray(value)
        line = "{}: {} {}".format(name, array.dtype, tuple(array.shape))
        if array.dtype.kind in "iub" and array.size:
            values, counts = np.unique(array, return_counts=True)
            if len(values) <= 12:
                line += "  values " + ", ".join("{}: {}".format(v, c) for v, c in zip(values.tolist(), counts.tolist()))
        elif array.size == 1:
            line += "  = {:.4g}".format(float(array.reshape(-1)[0]))
        print(line)
    if args.out:
        np.savez_compressed(args.out, **{k: np.asarray(v) for k, v in result.items()})
        print("saved to {}".format(os.path.abspath(args.out)))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    import surgkit

    model = surgkit.load(args.model, **args.load_kwargs)
    try:
        if model.role != "reasoner":
            raise surgkit.SurgKitError(
                "{} is a {}, not a model that answers questions".format(args.model, model.role.replace("_", " "))
            )
        answer = model.ask(os.path.abspath(args.image), args.question, **args.kwargs)
    finally:
        model.close()
    if args.json:
        print(json.dumps(answer.to_dict(), indent=2))
        return 0
    if answer.reasoning:
        print("[reasoning] " + answer.reasoning)
        print()
    print(answer.text)
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    import surgkit

    agent = surgkit.load(args.agent, **args.load_kwargs)
    try:
        if agent.role != "agent":
            raise surgkit.SurgKitError("{} is a {}, not an agent".format(args.agent, agent.role.replace("_", " ")))
        result = agent.run(args.task, **args.kwargs)
    finally:
        agent.close()
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=str))
        return 0
    for line in result.log:
        print("  " + line)
    if result.log:
        print()
    print(result.answer)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from surgkit.eval.benchmark import (
        BenchmarkConfig,
        format_table,
        parse_shard,
        run_benchmark,
        write_summary,
    )

    config = BenchmarkConfig.from_file(args.config)
    # Flushed line by line, so progress shows up when the output is piped to a file.
    output = run_benchmark(
        config, shard=parse_shard(args.shard), log=lambda line: print(line, flush=True)
    )
    print()
    print(format_table(write_summary(output)))
    print("results in {}".format(os.path.abspath(output)))
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    from surgkit.eval.benchmark import (
        _grid_order,
        compare_policies,
        format_table,
        read_results,
        write_summary,
    )

    print(format_table(write_summary(args.output)))
    if args.compare:
        a, b = args.compare
        rows = compare_policies(
            read_results(os.path.join(args.output, "results.jsonl")), a, b, order=_grid_order(args.output)
        )
        if not rows:
            print("no paired episodes of {} and {}".format(a, b))
            return 0
        print("Paired comparison, {} vs {} (exact McNemar test, Holm-adjusted)".format(a, b))
        table = [
            [
                r["env"],
                r["perturbation"],
                str(r["n"]),
                "{:.1%}".format(r["rate_a"]),
                "{:.1%}".format(r["rate_b"]),
                str(r["a_only"]),
                str(r["b_only"]),
                "{:.3g}".format(r["p_value"]),
                "{:.3g}".format(r["p_holm"]),
            ]
            for r in rows
        ]
        print(_table(table, ["env", "perturbation", "n", a, b, a + " only", b + " only", "p", "p (Holm)"]))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from surgkit.remote import worker

    return worker.main(
        [
            "--kind",
            args.kind,
            "--id",
            args.id,
            "--kwargs-json",
            args.kwargs_json,
            "--host",
            args.host,
            "--port",
            str(args.port),
        ]
    )


_COMMANDS = {
    "list": _cmd_list,
    "doctor": _cmd_doctor,
    "info": _cmd_info,
    "model": _cmd_model,
    "download": _cmd_download,
    "open-h": _cmd_open_h,
    "predict": _cmd_predict,
    "ask": _cmd_ask,
    "agent": _cmd_agent,
    "run": _cmd_run,
    "collect": _cmd_collect,
    "openloop": _cmd_openloop,
    "bench": _cmd_bench,
    "summary": _cmd_summary,
    "serve": _cmd_serve,
}


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        import surgkit

        print(surgkit.__version__)
        return 0
    if not args.command:
        parser.print_help()
        return 2
    from surgkit.errors import SurgKitError

    try:
        return _COMMANDS[args.command](args)
    except SurgKitError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
