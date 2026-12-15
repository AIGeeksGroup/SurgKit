"""Aggregate recorded six-view endpoints, with and without incomplete routes."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    groups = defaultdict(dict)
    policies = ("SCOUT", "Random", "Atlas")
    with (args.data / "online.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["budget"]) != 6:
                continue
            start = (row["case"], row["start"])
            if row["policy"] in groups[start]:
                raise ValueError(f"Duplicate endpoint at {start}")
            groups[start][row["policy"]] = row
    if len(groups) != 12 or any(set(g) != set(policies) for g in groups.values()):
        raise ValueError("Expected three policies at each of twelve shared starts")
    complete = [
        g
        for g in groups.values()
        if all(int(r["last_acquisition"]) == 6 for r in g.values())
    ]
    for label, rows in [
        ("All starts", list(groups.values())),
        ("Complete triplets", complete),
    ]:
        print(f"{label} (n={len(rows)})")
        for policy in policies:
            error = mean(float(g[policy]["L4_mm"]) for g in rows)
            print(f"  {policy:7} {error:.2f} mm")


if __name__ == "__main__":
    main()
