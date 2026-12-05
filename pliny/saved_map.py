"""Load a ROS trinary occupancy map and optional PLINY survey companions."""

from pathlib import Path
import json
import math

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree

from .exploration import FrontierExplorer


def read_map(path, layout):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "map.yaml"
    cfg = yaml.safe_load(path.read_text())
    if cfg.get("mode", "trinary") != "trinary":
        raise ValueError("PLINY expects a trinary ROS occupancy map")
    origin = np.asarray(cfg["origin"], dtype=float)
    res = float(cfg["resolution"])
    if origin.shape != (3,) or not np.isfinite(origin).all() or abs(origin[2]) > 1e-6:
        raise ValueError("Map must have a finite, axis-aligned origin in the Stretch start frame")
    if not math.isfinite(res) or res <= 0:
        raise ValueError("Invalid map resolution")
    low, high = float(cfg["free_thresh"]), float(cfg["occupied_thresh"])
    if not 0 <= low < high <= 1 or cfg.get("negate", 0) not in (0, 1):
        raise ValueError("Invalid trinary occupancy thresholds or negate flag")
    image = cv2.imread(str(path.parent / cfg["image"]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unable to read occupancy image for {path}")
    prob = image[::-1].astype(float) / 255.0
    if not cfg.get("negate", 0):
        prob = 1.0 - prob
    odds = np.where(prob > high, 10, np.where(prob < low, -10, 0)).astype(np.int8)
    # Interpret PLINY companions only alongside a matching PLINY map.yaml.
    companion = path.name == "map.yaml" and (path.parent / "exploration.json").is_file()
    if companion:
        meta = json.loads((path.parent / "exploration.json").read_text())
        if meta.get("layout") != layout:
            raise ValueError(f"Saved map layout {meta.get('layout')!r} differs from {layout!r}")
    explorer = FrontierExplorer(resolution=res, extent=res * 2 + 1)
    explorer.origin = origin[:2].copy()
    explorer._odds = odds
    x, y = explorer._cells([0, 0])
    if not 0 <= y < odds.shape[0] or not 0 <= x < odds.shape[1] or odds[y, x] > 0:
        raise ValueError("The standard robot start (0,0) is outside the map or occupied")
    state = path.with_name("survey-state.npz")
    if companion and state.is_file():
        with np.load(state, allow_pickle=False) as prior:
            odds = prior["odds"]
            trinary = np.where(odds >= 3, 100, np.where(odds < 0, 0, -1))
            if (
                not np.array_equal(trinary, explorer.grid)
                or not np.array_equal(prior["origin"], explorer.origin)
                or prior["resolution"].item() != res
            ):
                raise ValueError("Saved survey geometry does not match its occupancy map")
            explorer._odds = odds
            explorer._viewed_floor = set(map(tuple, prior["viewed_floor"]))
            explorer._travelled_cells = set(map(tuple, prior["travelled_cells"]))
            explorer._visited = list(prior["attempted_goals"])
    return explorer, path, companion


def save_survey_state(controller, folder):
    # A known lidar cell can still need a close camera view. Preserve both
    # kinds of coverage so resuming an inspected house does not repeat the tour.
    np.savez_compressed(
        folder / "survey-state.npz",
        odds=controller._odds,
        origin=controller.origin,
        resolution=controller.resolution,
        viewed_floor=np.asarray(sorted(controller._viewed_floor), dtype=np.int32).reshape(-1, 2),
        travelled_cells=np.asarray(sorted(controller._travelled_cells), dtype=np.int32).reshape(
            -1, 2
        ),
        attempted_goals=np.asarray(controller._visited, dtype=float).reshape(-1, 2),
    )


def seed_scan_matcher(controller, path, companion):
    cache = path.with_name("slam-surfaces.npz")
    if companion and cache.is_file():
        with np.load(cache, allow_pickle=False) as a:
            ref = a["surfaces"]
            if ref.ndim != 2 or ref.shape[1] != 4 or not np.isfinite(ref).all():
                raise ValueError("Invalid saved lidar surfaces")
    else:
        # Estimate local tangents on occupied cells of an ordinary PGM.
        rows, cols = np.nonzero(controller.grid == 100)
        xy = controller._xy(np.column_stack((cols, rows)))
        if len(xy) < 12:
            return
        distances, nearest = cKDTree(xy).query(xy, k=7)
        samples = xy[nearest]
        centered = samples - samples.mean(axis=1, keepdims=True)
        eig, vectors = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
        usable = (distances[:, -1] < 0.45) & (eig[:, 0] < 0.25 * eig[:, 1])
        ref = np.column_stack((xy, vectors[:, :, 0]))[usable]
    controller._surfaces = {
        tuple(c): tuple(row) for c, row in zip(controller._cells(ref[:, :2]), ref)
    }
    # The launch uses the same calibrated spawn point and heading as the saved run.
    # _match normally takes its stationary seed from the preceding accepted scan.
    # Leave _anchor unset so the first scan is actually matched.


def restore_semantics(perception, folder):
    semantic = folder / "semantic-map.json"
    cloud = folder / "semantic-surfaces.ply"
    if semantic.is_file():
        saved = json.loads(semantic.read_text())
        perception.memory.tracks = saved["tracks"]
        # A new view-0000 must be distinct from every frame of the previous survey.
        for track in perception.memory.tracks:
            track["views"] = ["prior/" + frame for frame in track["views"]]
    votes_file = folder / "surface-votes.npz"
    if votes_file.is_file():
        with np.load(votes_file, allow_pickle=False) as saved:
            if saved["voxel_size"].item() != perception.cloud.voxel_size:
                raise ValueError("Incompatible surface voxel size")
            for key, count, total in zip(
                saved["keys"], saved["counts"], saved["totals"], strict=True
            ):
                cell, cls = tuple(key[:3]), int(key[3])
                perception.cloud.voxels.setdefault(cell, {})[cls] = (int(count), total.copy())
        return
    if cloud.is_file():
        # Read only the ASCII PLY schema produced by PLINY's SurfaceCloud.save.
        with cloud.open() as f:
            if f.readline().strip() != "ply" or f.readline().strip() != "format ascii 1.0":
                raise ValueError("Expected the saved PLINY ASCII surface cloud")
            columns = []
            count = None
            for line in f:
                if line.startswith("element vertex "):
                    count = int(line.split()[2])
                elif line.startswith("property "):
                    columns.append(line.split()[-1])
                elif line.strip() == "end_header":
                    break
            if (
                columns != "x y z red green blue class_id confidence supporting_views".split()
                or count is None
            ):
                raise ValueError("Unexpected saved PLINY surface cloud schema")
            points = np.loadtxt(f, ndmin=2) if count else np.empty((0, 9))
            if points.shape != (count, 9) or not np.isfinite(points).all():
                raise ValueError("Incomplete saved PLINY surface cloud")
        for x, y, z, r, g, b, cls, confidence, views in points:
            key = tuple(np.floor(np.array([x, y, z]) / perception.cloud.voxel_size).astype(int))
            votes = perception.cloud.voxels.setdefault(key, {})
            n, total = votes.get(int(cls), (0, 0))
            votes[int(cls)] = (
                n + int(views),
                total + views * np.array([x, y, z, r, g, b, confidence]),
            )


def save_surface_votes(cloud, folder):
    keys, counts, totals = [], [], []
    for cell, votes in cloud.voxels.items():
        for cls, (count, total) in votes.items():
            keys.append((*cell, cls))
            counts.append(count)
            totals.append(total)
    np.savez_compressed(
        folder / "surface-votes.npz",
        voxel_size=cloud.voxel_size,
        keys=np.asarray(keys, dtype=np.int32).reshape(-1, 4),
        counts=np.asarray(counts, dtype=np.int64),
        totals=np.asarray(totals, dtype=np.float64).reshape(-1, 7),
    )
