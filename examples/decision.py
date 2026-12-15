"""Rank one set of candidate poses with the online SCOUT checkpoint."""

import argparse
import json
from pathlib import Path

from scout.policy import load_policy, rank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--index", type=int, default=0, choices=range(60), metavar="0-59"
    )
    args = parser.parse_args()
    record = json.loads((args.data / "decisions.json").read_text())[args.index]
    model = load_policy(args.models / "scout_online.safetensors")
    best, scores = rank(model, record["history"], record["candidates"])
    print(
        f"Anatomy {record['case']}, start {record['start']}, decision {record['step']}"
    )
    print("Node     Cost")
    for i, (node, score) in enumerate(zip(record["nodes"], scores)):
        marker = "  <- chosen" if i == best else ""
        print(f"{node:4}  {score:8.4f}{marker}")
    print("Recorded choice:", record["selected"])


if __name__ == "__main__":
    main()
