"""Entry point of a worker process: create one backend and serve it.

Run as ``python -m surgkit.remote.worker`` with the interpreter of the
environment in which the backend is installed.  ``surgkit serve`` is the same
program with a friendlier name.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="surgkit serve",
        description="Serve one simulator environment or one framework to other processes.",
    )
    parser.add_argument("--kind", choices=("simulator", "framework"), required=True)
    parser.add_argument("--id", required=True, help="environment id or framework name")
    parser.add_argument(
        "--kwargs-json", default="{}", help="keyword arguments for the backend, as a JSON object"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--ready-file", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--exit-on-disconnect",
        action="store_true",
        help="exit when the last client disconnects",
    )
    return parser


def _write_ready(path: Optional[str], data: Dict[str, Any]) -> None:
    if not path:
        return
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(data, handle)
    os.replace(temporary, path)  # atomic: the launcher never sees a partial file


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    # Simulators such as Isaac Sim read sys.argv themselves; our options must
    # not reach them.
    sys.argv = [sys.argv[0]]

    try:
        kwargs = json.loads(args.kwargs_json)
        if not isinstance(kwargs, dict):
            raise ValueError("--kwargs-json must be a JSON object")
        import surgkit
        from surgkit.remote.server import Server, env_handlers, framework_handlers

        if args.kind == "simulator":
            target = surgkit.make(args.id, where="local", **kwargs)
            handlers = env_handlers(target)
            description = {"kind": "simulator", "name": args.id}
        else:
            target = surgkit.load(args.id, where="local", **kwargs)
            handlers = framework_handlers(target)
            description = {"kind": "framework", "name": args.id, "role": target.role}
        server = Server(
            handlers,
            host=args.host,
            port=args.port,
            token=os.environ.get("SURGKIT_WORKER_TOKEN") or None,
            description=description,
            exit_on_disconnect=args.exit_on_disconnect,
        )
    except BaseException:
        error = traceback.format_exc()
        _write_ready(args.ready_file, {"error": error})
        sys.stderr.write(error)
        return 1

    host, port = server.address
    _write_ready(args.ready_file, {"host": host, "port": port, "pid": os.getpid()})
    print("surgkit worker: serving {} {} on {}:{}".format(args.kind, args.id, host, port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            target.close()
        except Exception:
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    sys.exit(main())
