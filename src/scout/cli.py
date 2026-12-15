"""SCOUT command line entry point."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .data import split
from .evaluate import evaluate, summarize
from .policy import load_policy, rank
from .train import train, train_panel

REVISIONS = {
    "model": "9d755c56d2cf3965a6a179afc0d8001897edf665",
    "dataset": "fd461bfcb56043c20a5111e97cdd81f49b0a7c1b",
}


def verify(path, checks):
    for filename, digest in checks.items():
        if (
            Path(filename).name != filename
            or hashlib.sha256((path / filename).read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Invalid file or digest: {filename}")


def replay(data, models, device):
    model = load_policy(models / "scout_online.safetensors", device)
    records = json.loads((data / "decisions.json").read_text())
    for row in records:
        idx, scores = rank(model, row["history"], row["candidates"])
        np.testing.assert_allclose(scores, row["scores"], rtol=1.0e-4, atol=1.0e-4)
        if row["nodes"][idx] != row["selected"]:
            raise ValueError(f"Decision mismatch at {row['case']} start {row['start']}")
    if len(records) != 60:
        raise ValueError("Expected 60 recorded decisions")
    print(f"Verified scores and actions for {len(records)} decisions.")


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ["download", "verify", "replay", "train", "evaluate"]:
        p = subs.add_parser(cmd)
        p.add_argument("--data", type=Path, default=Path("data"))
        if cmd != "train":
            p.add_argument("--models", type=Path, default=Path("models"))
        if cmd in ["download", "verify"]:
            continue
        p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
        if cmd == "replay":
            continue
        p.add_argument("--fold", type=int, choices=range(4))
        p.add_argument("--seed", type=int, choices=(17, 23))
        p.add_argument(
            "--objective", choices=["gain", "quality", "current_only"], default="gain"
        )
        p.add_argument("--out", type=Path, default=Path("runs"))
        if cmd == "train":
            p.add_argument("--epochs", type=int)
    args = ap.parse_args()
    if args.cmd == "download":
        from huggingface_hub import snapshot_download

        for repo, path in [("model", args.models), ("dataset", args.data)]:
            snapshot_download(
                "AIGeeksGroup/SCOUT",
                repo_type=repo,
                revision=REVISIONS[repo],
                local_dir=path,
            )
    if args.cmd in ["verify", "download"]:
        verify(
            args.data, json.loads((args.data / "manifest.json").read_text())["sha256"]
        )
        card = json.loads((args.models / "config.json").read_text())
        verify(args.models, {v["file"]: v["sha256"] for v in card["models"].values()})
        print("Dataset and model digests verified.")
        return
    if args.cmd == "replay":
        return replay(args.data, args.models, args.device)
    cfg = json.loads((args.data / "protocol.json").read_text())
    training = args.cmd == "train"
    if training and args.epochs is not None:
        if args.epochs < 1:
            ap.error("epochs must be positive")
        cfg["epochs"] = args.epochs
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in range(4) if args.fold is None else [args.fold]:
        bank, heldout = split(args.data, fold, cfg, args.device, training)
        if training:
            centers = {s.name: s.poses[:, :3, 3].mean(0) for s in bank}
            panel = train_panel(bank, cfg)
        atlas = np.mean([s.target for s in bank], axis=0)
        for seed in cfg["seeds"] if args.seed is None else [args.seed]:
            file = f"fold{fold}_{args.objective}_s{seed}.safetensors"
            if training:
                model = train(panel, args.objective, seed, cfg, centers, args.device)
                save_file(
                    {k: v.cpu().contiguous() for k, v in model.state_dict().items()},
                    args.out / file,
                )
                print("Saved", args.out / file)
            else:
                model = load_policy(args.models / file, args.device)
                for s in heldout:
                    rows.extend(
                        evaluate(
                            s, model, args.objective, seed, atlas, cfg, args.device
                        )
                    )
    if rows:
        metrics = summarize(rows)
        print(json.dumps(metrics, indent=2))
        report = {
            "objective": args.objective,
            "fold": args.fold,
            "seed": args.seed,
            "mean_mm": metrics,
            "observations": rows,
        }
        fold_label = "all" if args.fold is None else args.fold
        seed_label = "all" if args.seed is None else args.seed
        path = args.out / f"{args.objective}_fold{fold_label}_seed{seed_label}.json"
        path.write_text(json.dumps(report, default=lambda o: o.item()) + "\n")


if __name__ == "__main__":
    main()
