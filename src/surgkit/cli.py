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

    p = sub.add_parser("list", help="list simulators, frameworks or tasks")
    p.add_argument("what", choices=("simulators", "frameworks", "tasks"), nargs="?", default="simulators")
    p.add_argument("--simulator", help="only tasks of this simulator")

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
    "run": _cmd_run,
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
