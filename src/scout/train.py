"""Train a geometric policy from counterfactual one-step replays."""

import itertools

import numpy as np
import torch
from torch.nn import functional as F

from .geometry import inputs, mask_history, neighbors
from .policy import GainScorer


def matrix(case, draw, pivot):
    """Replicate the seeded training perturbation around the scan center."""
    rng = np.random.default_rng(
        np.random.SeedSequence([202612081, int(case[1:]), draw])
    )
    direction, axis = rng.normal(size=(2, 3))
    direction /= np.linalg.norm(direction)
    axis /= np.linalg.norm(axis)
    distance, degrees = rng.uniform(0.0, 1.0, 2) * [50.0, 30.0]
    result = np.eye(4)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.deg2rad(degrees)
    rot = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)

    result[:3, :3] = rot
    result[:3, 3] = (pivot - rot @ pivot) + distance * direction
    return result


def train_panel(scans, cfg):
    """Center alternative gains and contrast labels separately for each history."""
    blocks, gains, quality, sizes, owners = [], [], [], [], []
    for s in scans:
        rng = np.random.default_rng(31000 + int(s.name[1:]))
        starts = np.flatnonzero((s.neighbors >= 0).any(1))
        for _ in range(cfg["train_walks"]):
            h = [int(rng.choice(starts))]
            for step in range(1, 6):
                ids = neighbors(s, h)
                if not len(ids):
                    break
                if len(ids) > 1:
                    mu = s.points[h].mean(0)
                    err = np.linalg.norm(
                        (step * mu + s.points[ids]) / (step + 1) - s.target, axis=1
                    )
                    g = np.linalg.norm(mu - s.target) - err
                    q = s.quality[ids]
                    gains.extend(g - g.mean())
                    quality.extend(q - q.mean())
                    sizes.append(len(ids))
                    owners.extend([s.name] * len(ids))
                    blocks.append(inputs(s, h, ids))
                h.append(int(rng.choice(ids)))
    return (
        np.concatenate(blocks),
        np.array(gains),
        np.array(quality),
        np.array(sizes),
        np.array(owners),
    )


def train(panel, objective, seed, cfg, centers, device):
    raw, g, q, sizes, owners = panel
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = GainScorer(raw.shape[1]).to(device)
    x = torch.tensor(raw, device=device)
    if objective == "current_only":
        mask_history(x)
    y = q if objective == "quality" else g
    y = torch.as_tensor(y / y.std(), dtype=torch.float32, device=device)
    poses = []
    for epoch in range(1, cfg["epochs"] + 1):
        state = raw[:, :12].copy()
        for c in sorted(set(owners)):
            sel = owners == c
            mat = matrix(c, epoch, centers[c])
            state[sel, :3] = raw[sel, :3] @ mat[:3, :3].T + mat[:3, 3]
            state[sel, 3:] = (mat[:3, :3] @ raw[sel, 3:12].reshape(-1, 3, 3)).reshape(
                -1, 9
            )
        poses.append(state)
    pos = np.concatenate(poses)
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(0.001))
    net.mean[:12].copy_(
        torch.as_tensor(
            pos.mean(0, dtype=np.float64), dtype=torch.float32, device=device
        )
    )
    net.scale[:12].copy_(
        torch.as_tensor(
            pos.std(0, dtype=np.float64).clip(0.001), dtype=torch.float32, device=device
        )
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    boundaries = np.r_[0, np.cumsum(sizes)]
    indices = [np.arange(a, b) for a, b in itertools.pairwise(boundaries)]
    for state in poses:
        x[:, :12] = torch.as_tensor(state, device=device)
        order = rng.permutation(len(sizes))
        for off in range(0, len(order), cfg["histories_per_batch"]):
            hs = order[off : off + cfg["histories_per_batch"]]
            ix = np.concatenate([indices[i] for i in hs])
            group = torch.as_tensor(
                np.repeat(np.arange(len(hs)), sizes[hs]), device=device
            )
            n = torch.as_tensor(sizes[hs], device=device)
            p = net(x[ix])
            center = p.new_zeros(len(n)).index_add(0, group, p) / n
            loss = (
                F.smooth_l1_loss(p - center[group], y[ix], reduction="none") / n[group]
            ).sum() / len(n)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()
