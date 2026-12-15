"""Select a feasible motion from tracked history and candidate poses."""

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from .geometry import geom_features, mask_history, pose_features


class GainScorer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.layers = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.layers((x - self.mean) / self.scale).squeeze(-1)


def load_policy(path, device="cpu"):
    state = load_file(str(path), device="cpu")
    dim = state["mean"].numel()
    if dim not in (94, 880) or not torch.all(state["scale"] > 0):
        raise ValueError("Expected a valid SCOUT checkpoint")
    model = GainScorer(dim)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def rank(model, history, candidates, current_only=False):
    """Return the best candidate index and raw scores in input order."""
    hp, cp = np.asarray(history, float), np.asarray(candidates, float)
    for poses in (hp, cp):
        if (
            poses.ndim != 3
            or poses.shape[1:] != (4, 4)
            or not len(poses)
            or not np.isfinite(poses).all()
        ):
            raise ValueError("Expected finite, nonempty [n,4,4] poses")
    if len(hp) > 5:
        raise ValueError("The six-view budget has been reached")
    geometry = np.column_stack(
        (pose_features(hp, cp, cp[:, :3, 1]), geom_features(hp, cp))
    )
    online = model.mean.numel() == 880
    if current_only:
        if online:
            raise ValueError("Use a current_only cross-fitting checkpoint")
        mask_history(geometry)
    if online:
        # The online ablation kept the shared architecture with unused channels zeroed.
        geometry = np.pad(geometry, ((0, 0), (0, 880 - 94)))
    scores = model(torch.as_tensor(geometry, device=model.mean.device)).cpu().numpy()
    best = scores.argmin() if online else scores.argmax()
    return int(best), scores
