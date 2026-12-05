"""Add measured occupancy obstacles to the known course navigation grid."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from .saved_map import read_map


def course_map_origin(folder):
    """World pose of the robot when the map's local frame was initialized."""
    folder = Path(folder)
    manifest = folder / "exploration.json"
    origin = json.loads(manifest.read_text()).get("map_origin_world") if manifest.is_file() else None
    if origin is None and (folder / "course-state.npz").is_file():
        with np.load(folder / "course-state.npz", allow_pickle=False) as saved:
            origin = saved["world_trace"][0]
    if origin is None:
        origin = (3.04, -3.0, math.pi / 2)
    pose = np.asarray(origin, dtype=float)
    if pose.shape != (3,) or not np.isfinite(pose).all():
        raise ValueError(f"Invalid course map frame in {folder}")
    return pose


def apply_course_map(house, folder):
    survey, _, _ = read_map(Path(folder), "course")
    measured = survey.grid
    # Rasterize sensor obstacles in the course world's X,Y navigation grid.
    ox, oy, yaw = course_map_origin(folder)
    c, s = math.cos(yaw), math.sin(yaw)
    ix, iy = np.indices(house.clearance.shape)
    dx = (house.origin[0] - ox) + ix * house.resolution
    dy = (house.origin[1] - oy) + iy * house.resolution
    cells = survey._cells(np.stack((c * dx + s * dy, -s * dx + c * dy), axis=-1))
    col, row = cells[..., 0], cells[..., 1]
    inside = (row >= 0) & (row < measured.shape[0]) & (col >= 0) & (col < measured.shape[1])
    house.clearance[~inside] = 0
    if np.any(measured == 100):
        # HouseMap.route already adds half of its own cell to the requested
        # clearance. Convert the measured distances to that same convention.
        clearance = distance_transform_edt(measured != 100) * survey.resolution
        padding = 0.5 * (house.resolution - survey.resolution)
        house.clearance[inside] = np.minimum(house.clearance[inside], clearance[row[inside], col[inside]] + padding)
