"""Simulation graphs, frozen 5-neighbor retrieval and split isolation."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class Case:
    name: str
    poses: np.ndarray
    features: np.ndarray
    target: np.ndarray
    neighbors: np.ndarray
    normals: np.ndarray
    quality: np.ndarray
    points: np.ndarray | None = None


def load_case(root, name):
    with np.load(root / (name + ".npz"), allow_pickle=False) as d:
        pose = d["poses"].astype(float)
        feat = d["features"].astype(np.float32)
        target = d["target"].astype(float)
        graph = d["neighbors"].astype(int)
        quality = d["quality"].astype(float)
    n = len(feat)
    if (
        not n
        or pose.shape != (n, 4, 4)
        or target.shape != (3,)
        or feat.shape != (n, 384)
        or graph.shape != (n, 14)
        or np.any((graph < -1) | (graph >= n))
        or quality.shape != (n,)
        or not np.allclose(pose[:, 3, :], [0, 0, 0, 1])
        or not all(np.isfinite(a).all() for a in (pose, target, feat, quality))
        or not np.allclose(
            pose[:, :3, :3].transpose(0, 2, 1) @ pose[:, :3, :3], np.eye(3), atol=2e-3
        )
    ):
        raise ValueError(f"Invalid scan fields in {name}")
    normals = pose[:, :3, 1]
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    return Case(name, pose, feat, target, graph, normals, quality)


def vector_to_probe(case, world):
    return np.einsum("nji,nj->ni", case.poses[:, :3, :3], world)


def offsets(case):
    return vector_to_probe(case, case.target - case.poses[:, :3, 3])


def retrieve(query, refs, device):
    """Predict target coordinates from the reference anatomies only."""
    if not refs or any(r.name == query.name for r in refs):
        raise ValueError("Use a nonempty reference bank excluding the query anatomy")
    feats = np.concatenate([r.features for r in refs])
    ref = F.normalize(torch.as_tensor(feats, device=device), dim=1)
    labels = torch.as_tensor(
        np.concatenate([offsets(r) for r in refs]), device=device, dtype=torch.float32
    )
    query_feats = F.normalize(torch.as_tensor(query.features, device=device), dim=1)
    with torch.no_grad():
        chunks = [
            labels[(q @ ref.T).topk(min(5, len(ref)), dim=1).indices]
            .mean(1)
            .cpu()
            .numpy()
            for q in query_feats.split(256)
        ]
    pred = np.concatenate(chunks)
    return query.poses[:, :3, 3] + (query.poses[:, :3, :3] @ pred[:, :, None])[:, :, 0]


def split(data, fold, config, device, training=False):
    test = set(config["folds"][fold])
    scans = [
        load_case(data, c)
        for c in sorted(name for group in config["folds"] for name in group)
    ]
    bank = [s for s in scans if s.name not in test]
    heldout = [s for s in scans if s.name in test]
    if len(bank) != 9 or len(heldout) != 3 or len({s.name for s in scans}) != 12:
        raise ValueError("Expected twelve unique anatomies in four groups")
    for s in bank if training else heldout:
        refs = [ref for ref in bank if ref.name != s.name]
        s.points = retrieve(s, refs, device)
    return bank, heldout
