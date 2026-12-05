"""Fuse depth-registered SegFormer predictions into a semantic surface cloud."""

import math
from pathlib import Path

import numpy as np


class SurfaceCloud:
    """Each viewpoint casts one winning class vote per observed voxel."""

    def __init__(self, voxel_size=0.10, stride=6, min_confidence=0.4):
        if voxel_size <= 0 or stride < 1 or not 0 <= min_confidence <= 1:
            raise ValueError("Invalid surface cloud parameters")
        self.voxel_size = voxel_size
        self.stride = stride
        self.min_confidence = min_confidence
        self.voxels = {}

    def add(self, rgb, depth, label_mask, confidence, K, base_from_optical, pose):
        if depth.ndim != 2 or depth.shape != label_mask.shape or depth.shape != confidence.shape:
            raise ValueError("Depth, class and confidence images must be aligned")
        if rgb.shape != (*depth.shape, 3) or confidence.dtype != np.uint8:
            raise ValueError("Expected aligned RGB and a uint8 confidence image")
        v, u = np.mgrid[0 : depth.shape[0] : self.stride, 0 : depth.shape[1] : self.stride]
        z = depth[v, u]
        keep = (
            np.isfinite(z)
            & (z >= 0.18)
            & (z <= 5.0)
            & (confidence[v, u] >= 255 * self.min_confidence)
        )
        v, u, z = v[keep], u[keep], z[keep]
        if not len(z):
            return
        rays = np.column_stack((u, v, np.ones(len(z)))) @ np.linalg.inv(K).T
        optical = rays * z[:, None]
        base = np.asarray(base_from_optical)
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        xyz = (optical @ base[:3, :3].T + base[:3, 3]) @ rotation.T + [x, y, 0.0]
        indices = np.floor(xyz / self.voxel_size).astype(np.int64)
        label = label_mask[v, u]
        score = confidence[v, u].astype(float) / 255.0
        keys, inverse = np.unique(np.column_stack((indices, label)), axis=0, return_inverse=True)
        counts = np.bincount(inverse)
        features = np.column_stack((xyz, rgb[v, u], score))
        means = np.column_stack([np.bincount(inverse, weights=col) / counts for col in features.T])
        # First favor pixel majority, then mean confidence, then lower class ID.
        order = np.lexsort((keys[:, 3], -means[:, 6], -counts, keys[:, 2], keys[:, 1], keys[:, 0]))
        first = np.r_[True, np.any(np.diff(keys[order, :3], axis=0) != 0, axis=1)]
        for i in order[first]:
            voxel, cls = tuple(keys[i, :3]), int(keys[i, 3])
            votes = self.voxels.setdefault(voxel, {})
            if cls in votes:
                views, totals = votes[cls]
                votes[cls] = views + 1, totals + means[i]
            else:
                votes[cls] = 1, means[i].copy()

    def points(self):
        """Yield the winning xyz, RGB, class, confidence and support of each mapped voxel."""
        for _, classes in sorted(self.voxels.items()):
            cls, (views, totals) = max(classes.items(), key=lambda v: (v[1][0], v[1][1][6], -v[0]))
            x, y, z, r, g, b, confidence = totals / views
            yield (x, y, z, round(r), round(g), round(b), cls, confidence, views)

    def save(self, output_dir):
        """Write an ASCII PLY with original camera colors and ADE20K class IDs."""
        path = Path(output_dir) / "semantic-surfaces.ply"
        with path.open("w", encoding="ascii") as f:
            f.write("ply\nformat ascii 1.0\ncomment map frame in meters, x forward y left z up\n")
            f.write(f"element vertex {len(self.voxels)}\n")
            for prop in (
                "float x",
                "float y",
                "float z",
                "uchar red",
                "uchar green",
                "uchar blue",
                "uchar class_id",
                "float confidence",
                "uint supporting_views",
            ):
                f.write(f"property {prop}\n")
            f.write("end_header\n")
            for x, y, z, r, g, b, cls, confidence, views in self.points():
                f.write(
                    f"{x:.4f} {y:.4f} {z:.4f} {r:.0f} {g:.0f} {b:.0f} {cls} {confidence:.4f} {views}\n"
                )
        return path
