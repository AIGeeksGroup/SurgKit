"""Fast, offline checks on synthetic scans and transparent toy networks."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scout.cli import verify
from scout.data import load_case, retrieve
from scout.evaluate import evaluate, summarize
from scout.geometry import geom_features, neighbors
from scout.policy import GainScorer, rank
from scout.train import train_panel


def poses(n):
    return np.repeat(np.eye(4)[None], n, axis=0)


def tiny_scan():
    return SimpleNamespace(
        name="s0001",
        poses=poses(3),
        normals=poses(3)[:, :3, 1],
        points=np.array([[2, 0, 0], [0, 0, 0], [6, 0, 0]]),
        target=np.zeros(3),
        quality=np.array([0.0, 5.0, 9.0]),
        neighbors=np.array([[0, 1, -1, 2, 1], [-1] * 5, [-1] * 5]),
    )


def test_parallel_planes():
    cp = poses(3)
    cp[:, 1, 3] = (0, 5, 6)
    np.testing.assert_array_equal(geom_features(poses(1), cp), [[1, 1], [1, 1], [0, 0]])


def test_distinct_feasible_actions():
    scan = tiny_scan()
    assert neighbors(scan, [0]).tolist() == [1, 2]
    assert neighbors(scan, [2, 0]).tolist() == [1]


def test_gain_and_contrast_are_centered_per_history():
    x, g, q, sizes, _ = train_panel([tiny_scan()], {"train_walks": 1})
    assert x.shape == (2, 94)
    assert sizes.tolist() == [2]
    # Both actions start at 2 mm. Their separate errors are 1 and 4 mm.
    np.testing.assert_allclose(g, [1.5, -1.5])
    np.testing.assert_allclose(q, [-2, 2])


@pytest.mark.parametrize("dim, winner", [(94, 1), (880, 0)])
def test_score_direction(dim, winner):
    model = GainScorer(dim)
    # Construct a model that returns the candidate x translation.
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.layers[0].weight[0, 77] = 1
        model.layers[2].weight[0, 0] = 1
        model.layers[4].weight[0, 0] = 1
    cp = poses(2)
    cp[:, 0, 3] = [1, 2]
    choice, values = rank(model, poses(1), cp)
    assert choice == winner
    np.testing.assert_array_equal(values, [1, 2])


@pytest.mark.parametrize("nh,nc", [(0, 1), (6, 1), (1, 0)])
def test_invalid_decision(nh, nc):
    with pytest.raises(ValueError):
        rank(GainScorer(94), poses(nh), poses(nc))


def test_no_self_retrieval():
    scan = tiny_scan()
    with pytest.raises(ValueError, match="excluding"):
        retrieve(scan, [scan], "cpu")


def test_exhaustion_keeps_last_estimate():
    rows = list(
        evaluate(
            tiny_scan(),
            GainScorer(94),
            "gain",
            17,
            np.zeros(3),
            {"controls": ["fixed"], "eval_starts": 1},
            "cpu",
        )
    )
    assert max(r["step"] for r in rows) == 2
    assert summarize(rows)["fixed"] == 1


def test_invalid_edge(tmp_path):
    np.savez(
        tmp_path / "scan.npz",
        poses=poses(1),
        features=np.ones((1, 384)),
        target=np.zeros(3),
        quality=np.ones(1),
        neighbors=np.full((1, 14), 1),
    )
    with pytest.raises(ValueError, match="Invalid scan"):
        load_case(tmp_path, "scan")


def test_manifest(tmp_path):
    file = tmp_path / "payload"
    file.write_bytes(b"original")
    manifest = {file.name: hashlib.sha256(file.read_bytes()).hexdigest()}
    verify(tmp_path, manifest)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(tmp_path, manifest)
    with pytest.raises(ValueError):
        verify(tmp_path, {"../payload": manifest[file.name]})
