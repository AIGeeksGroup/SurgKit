"""Pre-acquisition pose features and overlap of finite ultrasound planes."""

import numpy as np


def pose_features(hp, cp, normals):
    pose = hp[-1]
    rot, origin = pose[:3, :3], pose[:3, 3]
    rel_hist = np.zeros((5, 13))
    rel_hist[: len(hp)] = np.column_stack(
        [
            np.ones(len(hp)),
            (hp[:, :3, 3] - origin) @ rot,
            (rot.T @ hp[:, :3, :3]).reshape(len(hp), 9),
        ]
    )
    context = np.r_[origin, rot.ravel(), rel_hist.ravel()]
    return np.column_stack(
        [
            np.broadcast_to(context, (len(cp), len(context))),
            (cp[:, :3, 3] - origin) @ rot,
            (rot.T @ cp[:, :3, :3]).reshape(len(cp), 9),
            normals @ rot,
        ]
    ).astype(np.float32)


PIXEL_MM = 0.5
LATERAL, DEPTH, TILE = 150, 200, 10
SLAB_HALF_MM = 5.0
# Native label_img_slicer (world X,Y,Z = local lateral, elevation, depth
# transformed by probe pose); US_slicer emits (batch, depth, lateral, channel).
xs = (np.arange(0, LATERAL, TILE) + (TILE - 1) / 2 - LATERAL // 2) * PIXEL_MM
zs = (np.arange(0, DEPTH, TILE) + (TILE - 1) / 2) * PIXEL_MM
X, Z = [a.reshape(-1) for a in np.meshgrid(xs, zs)]
N_TILES = len(X)


def coverage(observed_poses, candidate_poses):
    """Test native source-tile centers against a bounded candidate-plane slab."""
    hp = np.asarray(observed_poses)
    cp = np.asarray(candidate_poses)
    # For each source, express its face origin and the two in-plane axes in each
    # candidate frame. This representation also works for parallel planes.
    origin = np.einsum(
        "hcj,cjk->hck", hp[:, None, :3, 3] - cp[None, :, :3, 3], cp[:, :3, :3]
    )
    lat = np.einsum("hj,cjk->hck", hp[:, :3, 0], cp[:, :3, :3])
    depth = np.einsum("hj,cjk->hck", hp[:, :3, 2], cp[:, :3, :3])

    def axis(k):
        return origin[:, :, k, None] + lat[:, :, k, None] * X + depth[:, :, k, None] * Z

    lateral, elevation, axial = axis(0), axis(1), axis(2)
    return (
        (lateral >= -LATERAL // 2 * PIXEL_MM)
        & (lateral <= (LATERAL // 2 - 1) * PIXEL_MM)
        & (axial >= 0)
        & (axial <= (DEPTH - 1) * PIXEL_MM)
        & (np.abs(elevation) <= SLAB_HALF_MM)
    )


def geom_features(observed_poses, candidate_poses):
    fractions = coverage(observed_poses, candidate_poses).mean(axis=2)
    return np.column_stack((fractions[-1], fractions.mean(axis=0))).astype(np.float32)


def inputs(scan, h, ids):
    hp, cp = scan.poses[h], scan.poses[ids]
    return np.column_stack(
        (pose_features(hp, cp, scan.normals[ids]), geom_features(hp, cp))
    )


def plane_distance(poses, target):
    local = np.einsum("nji,nj->ni", poses[:, :3, :3], target - poses[:, :3, 3])
    inside = np.clip(local, [-37.5, 0, 0], [37.0, 0, 99.5])
    return np.linalg.norm(local - inside, axis=1)


def neighbors(scan, h):
    # Keep the first valid command in supplied physical command order for 'fixed'.
    return np.asarray(
        list(
            dict.fromkeys(
                int(i) for i in scan.neighbors[h[-1]] if i >= 0 and i not in h
            )
        ),
        dtype=int,
    )


def mask_history(features):
    """Mask relative history and both overlap features in place for the ablation."""
    features[:, 12:77] = 0
    features[:, 92:94] = 0
