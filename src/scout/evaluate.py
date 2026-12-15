"""Replay policies at the prespecified starts and average endpoints."""

import numpy as np
import torch

from .geometry import geom_features, inputs, mask_history, neighbors, plane_distance


def evaluate(scan, net, name, seed, atlas, cfg, device):
    eligible = np.flatnonzero((scan.neighbors >= 0).any(1))
    starts = np.random.default_rng(22700 + int(scan.name[1:])).choice(
        eligible, cfg["eval_starts"], replace=False
    )
    models = [name] + (cfg["controls"] if name == "gain" else [])
    for policy in models:
        for start in starts:
            h = [int(start)]
            rng = np.random.default_rng([445, seed, int(scan.name[1:]), int(start)])
            for step in range(1, 7):
                mu = scan.points[h].mean(0)
                yield {
                    "case": scan.name,
                    "seed": seed,
                    "model": policy,
                    "start": start,
                    "step": step,
                    "view": h[-1],
                    "x": mu[0],
                    "y": mu[1],
                    "z": mu[2],
                    "error_mm": np.linalg.norm(mu - scan.target),
                    "atlas_mm": np.linalg.norm(atlas - scan.target),
                }
                ids = neighbors(scan, h)
                if not len(ids) or step == 6:
                    break
                if policy == name:
                    with torch.no_grad():
                        features = inputs(scan, h, ids)
                        if name == "current_only":
                            mask_history(features)
                        chosen = (
                            net(torch.as_tensor(features, device=device))
                            .argmax()
                            .item()
                        )
                elif policy == "random":
                    chosen = rng.integers(len(ids))
                elif policy == "fixed":
                    chosen = 0
                elif policy == "minimum_overlap":
                    chosen = geom_features(scan.poses[h], scan.poses[ids])[
                        :, 1
                    ].argmin()
                elif policy == "greedy_oracle":
                    chosen = np.linalg.norm(
                        (step * mu + scan.points[ids]) / (step + 1) - scan.target,
                        axis=1,
                    ).argmin()
                elif policy in ("target_plane_atlas", "target_plane_observed"):
                    target = atlas if policy == "target_plane_atlas" else mu
                    chosen = plane_distance(scan.poses[ids], target).argmin()
                else:
                    raise ValueError(f"Unknown policy: {policy}")
                h.append(int(ids[chosen]))


def summarize(rows):
    # The last observed estimate survives until budget six for exhausted paths.
    endpoints = {}
    for r in rows:
        endpoints[r["case"], r["seed"], r["model"], r["start"]] = r["error_mm"]
    return {
        p: float(np.mean([v for (_, _, m, _), v in endpoints.items() if m == p]))
        for p in sorted({k[2] for k in endpoints})
    }
