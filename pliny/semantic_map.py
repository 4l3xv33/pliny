"""Project pretrained image predictions into the map frame using measured depth."""

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _continuous_mask_patch(pixels, z, intrinsics):
    """Find one dominant surface in the sparse samples of an extended mask."""
    if len(z) < 8:
        return None
    # Compare adjacent image rays in metres at the nearer of the two depths.
    # Allow depth to change along a tilted surface but break links across gaps.
    rays_xy = pixels / np.array([intrinsics[0, 0], intrinsics[1, 1]])
    distances, neighbors = cKDTree(rays_xy).query(rays_xy, k=7)
    neighbors = neighbors[:, 1:]
    lateral = distances[:, 1:] * np.minimum(z[:, None], z[neighbors])
    jumps = np.abs(z[:, None] - z[neighbors])
    rows, cols = np.nonzero((lateral <= 0.16) & (jumps <= 0.04 + 1.25 * lateral))
    graph = coo_matrix((np.ones(len(rows)), (rows, neighbors[rows, cols])), shape=(len(z), len(z)))
    _, labels = connected_components(graph, directed=False)
    counts = np.bincount(labels)
    largest = np.argmax(counts)
    if counts[largest] < max(8, 2 * len(z) / 3):
        return None
    return labels == largest


def localize(prediction, depth, intrinsics, base_from_optical, pose):
    """Represent a depth-supported visible patch by an actual measured point."""
    pixels = np.asarray(prediction["pixels_uv"], dtype=int).reshape(-1, 2)
    h, w = depth.shape
    pixels = pixels[
        (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
    ]
    if not len(pixels):
        return None
    z = depth[pixels[:, 1], pixels[:, 0]]
    valid = np.isfinite(z) & (z >= 0.18) & (z <= 5.0)
    pixels, z = pixels[valid], z[valid]
    if len(z) < 3:
        return None
    median = np.median(z)
    # Box predictions can straddle a wall behind an object. Discard mixed depths
    # unless a majority supports a single surface and report the residual spread.
    near = abs(z - median) <= max(0.10, 0.08 * median)
    if np.count_nonzero(near) < max(3, len(z) * 0.5):
        if "mask_area_px" not in prediction:
            return None
        near = _continuous_mask_patch(pixels, z, intrinsics)
        if near is None:
            return None
    pixels, z = pixels[near], z[near]
    center = np.median(pixels, axis=0)
    idx = np.argmin(np.sum((pixels - center) ** 2, axis=1))
    rays = np.column_stack((pixels, np.ones(len(z)))) @ np.linalg.inv(intrinsics).T
    optical = rays * z[:, None]
    points_base = optical @ base_from_optical[:3, :3].T + base_from_optical[:3, 3]
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    points_map = points_base @ rotation.T + [x, y, 0]
    return dict(
        position_m=points_map[idx].tolist(),
        depth_samples=len(z),
        sample_bounds_m=[points_map.min(axis=0).tolist(), points_map.max(axis=0).tolist()],
        depth_range_m=[float(z.min()), float(z.max())],
    )


class SemanticMap:
    """Retain per-view evidence and group nearby patches with the same model label."""

    def __init__(self):
        self.tracks = []

    def add(self, observation):
        position = np.asarray(observation["position_m"])
        candidates = [
            (np.linalg.norm(position - track["position_m"]), i)
            for i, track in enumerate(self.tracks)
            if (observation["source"], observation["label"]) == (track["source"], track["label"])
        ]
        distance, index = min(candidates, default=(math.inf, -1))
        if distance > 0.45:
            self.tracks.append(
                dict(
                    source=observation["source"],
                    label=observation["label"],
                    position_m=position.tolist(),
                    samples=0,
                    views=[],
                    max_confidence=0.0,
                )
            )
            index = len(self.tracks) - 1
        track = self.tracks[index]
        track["samples"] += 1
        track["position_m"] = (
            track["position_m"] + (position - track["position_m"]) / track["samples"]
        ).tolist()
        track["max_confidence"] = max(track["max_confidence"], observation["confidence"])
        if observation["frame"] not in track["views"]:
            track["views"].append(observation["frame"])
        return index
