"""Partition observed free space at wall gaps and name regions from mapped landmarks.

All coordinates use the SLAM map frame. Aligned-wall gap detection is intended for
indoor floor plans with a dominant pair of wall bearings. Unknown cells never add
floor area. Region names are revisable hypotheses, with the cues kept in the output.
"""

from collections import defaultdict
import math

import cv2
import numpy as np
from scipy import ndimage


def wall_bearing(occupied, resolution):
    lines = cv2.HoughLinesP(
        occupied,
        1,
        np.pi / 180,
        threshold=max(7, round(0.85 / resolution)),
        minLineLength=max(7, round(1.0 / resolution)),
        maxLineGap=max(1, round(0.18 / resolution)),
    )
    if lines is None:
        return None
    vectors = lines[:, 0, 2:] - lines[:, 0, :2]
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    weights = np.hypot(*vectors.T)
    # The fourth harmonic groups perpendicular and opposite bearings.
    resultant = np.sum(weights * np.exp(4j * angles))
    if abs(resultant) < 0.45 * weights.sum():
        return None
    return float(np.angle(resultant) / 4)


def door_cuts(occupied, free, resolution):
    # Collect neighboring occupied pixels into wall segments. A candidate doorway
    # needs a substantial, collinear wall on both sides and measured free space
    # between those walls. Furniture may still imitate a doorway.
    wall = cv2.dilate(occupied, np.ones((3, 1), np.uint8))
    width = max(1, round(0.20 / resolution)) | 1
    wall = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, np.ones((1, width), np.uint8))
    cuts = np.zeros_like(wall)
    for y, row in enumerate(wall):
        edges = np.flatnonzero(np.diff(np.r_[False, row > 0, False])).reshape(-1, 2)
        segments = [(a, b) for a, b in edges if (b - a) * resolution >= 0.50]
        for (_, a), (b, _) in zip(segments, segments[1:]):
            if 0.55 <= (b - a) * resolution <= 1.85 and free[y, a:b].mean() >= 0.75:
                cuts[y, a - 1 : b + 1] = 1
    return cuts


def doorway_segments(labels, resolution):
    """Fit a divider to each shared boundary between two observed floor regions."""
    contacts = defaultdict(list)
    for dy, dx in ((1, 0), (0, 1)):
        rows, cols = labels.shape
        a = labels[: rows - dy, : cols - dx]
        b = labels[dy:, dx:]
        ys, xs = np.where((a > 0) & (b > 0) & (a != b))
        for y, x in zip(ys, xs):
            pair = tuple(sorted((int(a[y, x]), int(b[y, x]))))
            contacts[pair].append((x + dx / 2, y + dy / 2))
    for points in contacts.values():
        pts = np.asarray(points)
        if len(pts) < 4:
            continue
        mean = pts.mean(axis=0)
        _, _, axes = np.linalg.svd(pts - mean, full_matrices=False)
        along, across = ((pts - mean) @ axes.T).T
        length = np.ptp(along) * resolution
        if 0.4 <= length <= 2.0 and np.ptp(across) * resolution <= 0.35:
            yield mean + np.outer([along.min(), along.max()], axes[0])


def supported_doorway(segment, occupied, floor, resolution):
    """Keep an observed divider only while measured wall returns bracket the passage."""
    a, b = segment
    tangent = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-tangent[1], tangent[0]])
    across = np.arange(-0.16, 0.17, resolution) / resolution
    h, w = floor.shape
    for end, direction in ((a, -1), (b, 1)):
        along = np.arange(-0.05, 0.41, resolution) * direction / resolution
        sample = end + along[:, None, None] * tangent + across[None, :, None] * normal
        x, y = np.moveaxis(np.rint(sample).astype(int), -1, 0)
        valid = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        walls = valid & occupied[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
        if walls.any(axis=1).sum() * resolution < 0.15:
            return False
    x, y = np.rint(np.linspace(a, b, max(3, round(np.linalg.norm(b - a))))).astype(int).T
    return bool(floor[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)].mean() >= 0.6)


def regions_from_grid(grid, resolution, old_doors=()):
    """Return labels of observed navigable regions; zero marks everything else."""
    labels = np.zeros(grid.shape, np.int32)
    rows, cols = np.where(grid >= 0)
    if not len(rows):
        return labels
    y0, y1 = max(0, rows.min() - 2), min(grid.shape[0], rows.max() + 3)
    x0, x1 = max(0, cols.min() - 2), min(grid.shape[1], cols.max() + 3)
    crop = grid[y0:y1, x0:x1]
    occupied = np.uint8(crop >= 65)
    bearing = wall_bearing(occupied, resolution)
    h, w = crop.shape
    # Allow the rotated image to expand without clipping its corners.
    theta = bearing if bearing is not None else 0.0
    sc, ss = abs(math.cos(theta)), abs(math.sin(theta))
    width, height = math.ceil(w * sc + h * ss) + 4, math.ceil(w * ss + h * sc) + 4
    affine = cv2.getRotationMatrix2D((w / 2, h / 2), math.degrees(theta), 1)
    affine[:, 2] += [(width - w) / 2, (height - h) / 2]
    # A diagonal wall can fall between raster centers. Check both sampling phases
    # and project the detected doorways back onto the original grid.
    floor = crop == 0
    # Apply the same one-cell margin to observed walls and doorway cuts. A
    # small scan gap beside a cut must not reconnect the two room cores.
    # This affects segmentation only; navigation keeps the original grid.
    cuts = occupied.copy()
    if bearing is not None:
        raster = np.where(floor, 1, 2 * occupied).astype(np.uint8)
        for phase in (0.0, 0.5):
            matrix = affine.copy()
            matrix[:, 2] += phase
            aligned = cv2.warpAffine(raster, matrix, (width, height), flags=cv2.INTER_NEAREST)
            free, walls = aligned == 1, np.uint8(aligned == 2)
            doors = door_cuts(walls, free, resolution) | door_cuts(walls.T, free.T, resolution).T
            cuts |= cv2.warpAffine(
                doors, matrix, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
            )
    for segment in old_doors:
        door = np.asarray(segment) - [x0, y0]
        if supported_doorway(door, occupied, floor, resolution):
            a, b = door
            offset = 0.30 / resolution * (b - a) / np.linalg.norm(b - a)
            cv2.line(
                cuts,
                tuple(np.rint(a - offset).astype(int)),
                tuple(np.rint(b + offset).astype(int)),
                1,
                2,
            )
    separated = floor & ~cv2.dilate(cuts, np.ones((3, 3), np.uint8)).astype(bool)
    # Suppress single-pixel scan leaks. Grow accepted cores back to observed cells.
    cores = cv2.erode(separated.astype(np.uint8), np.ones((3, 3), np.uint8))
    _, components, stats, _ = cv2.connectedComponentsWithStats(cores, connectivity=4)
    keep = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] * resolution**2 >= 1.5) + 1
    valid = np.isin(components, keep)
    if not np.any(valid):
        return labels
    distance, indices = ndimage.distance_transform_edt(~valid, return_indices=True)
    # Recover the extra cell of margin as floor labels are returned to the map.
    # Doorway neighbors should meet on free floor after their cores are separated.
    grown = np.where(floor & (distance * resolution <= 0.30 + resolution), components[tuple(indices)], 0)
    labels[y0:y1, x0:x1] = grown
    return labels


# Cues are grouped by meaning, so e.g. "sofa" and "couch" do not count twice.
CUES = {
    "kitchen": {
        "refrigerator": (2.3, ("refrigerator", "fridge")),
        "oven": (2.3, ("oven", "stove", "microwave")),
        "sink": (1.35, ("sink",)),
        "counter": (1.2, ("counter", "countertop", "kitchen island")),
        "cabinets": (0.85, ("cabinet", "cupboard", "kitchen cabinet")),
    },
    "bedroom": {
        "bed": (2.5, ("bed",)),
        "nightstand": (1.55, ("nightstand", "night stand", "bedside table")),
        "bedding": (0.7, ("pillow", "blanket")),
    },
    "living room": {
        "sofa": (2.3, ("sofa", "couch")),
        "coffee table": (2.15, ("coffee table",)),
        "armchair": (1.1, ("armchair",)),
        "television": (0.9, ("tv", "television receiver", "television")),
        "table": (0.55, ("table", "dining table")),
    },
}
CUE_BY_LABEL = {
    alias: (room, cue, weight)
    for room, cues in CUES.items()
    for cue, (weight, aliases) in cues.items()
    for alias in aliases
}


# A more general detection can corroborate a nearby specific one. A screen
# alone gives no room vote; a generic table alone retains its weak table vote.
CUE_BY_LABEL["screen"] = ("living room", "screen", 0.0)
CUE_FAMILY = {"screen": "television", "table": "coffee table"}


def landmark_votes(tracks):
    """Return one vote per cue, supported by views of one physical landmark."""
    families = defaultdict(list)
    for track in sorted(tracks, key=lambda t: (-t["max_confidence"], t["label"], tuple(t["position_m"]))):
        key = CUE_BY_LABEL.get(track["label"].lower().strip())
        if key is None:
            continue
        room, cue, weight = key
        confidence = float(track["max_confidence"])
        position = track["position_m"]
        if confidence < 0.40 or (cue == "bed" and not 0.20 <= position[2] <= 1.5):
            continue
        clusters = families[room, CUE_FAMILY.get(cue, cue)]
        # Depth projections from the two models can fall on adjoining parts
        # of the same object. Limit the full cluster diameter to half a meter
        # so a chain of patches cannot join separate pieces of furniture.
        distance, index = min(
            ((max(math.dist(position, t["position_m"]) for t in cluster), i)
             for i, cluster in enumerate(clusters)),
            default=(math.inf, -1),
        )
        if distance > 0.5:
            clusters.append([track])
        else:
            clusters[index].append(track)

    votes = defaultdict(dict)
    for (room, family), clusters in families.items():
        for cluster in clusters:
            names = [CUE_BY_LABEL[t["label"].lower().strip()] for t in cluster]
            _, cue, weight = max(names, key=lambda name: name[2])
            if not weight:
                continue
            specific = [t for t, name in zip(cluster, names) if name[1] == cue]
            specific_views = {v for t in specific for v in t["views"]}
            views = {v for t in cluster for v in t["views"]}
            confidence = max(t["max_confidence"] for t in specific)
            score = weight * min(1.0, 0.55 + 0.20 * (len(views) - 1)) * (0.6 + 0.4 * confidence)
            if cue in votes[room] and votes[room][cue][0] >= score:
                continue
            detail = dict(cue=cue, views=len(views), max_confidence=round(confidence, 2))
            if views - specific_views:
                detail["specific_views"] = len(specific_views)
                detail["supporting_cue"] = next(name[1] for name in names if name[1] != cue)
            votes[room][cue] = (score, detail)
    return votes


def semantic_name(tracks, hull, resolution, neighbors):
    scores, evidence = {}, {}
    for room, votes in landmark_votes(tracks).items():
        scores[room] = sum(score for score, _ in votes.values())
        evidence[room] = [votes[cue][1] for cue in sorted(votes)]

    # A hallway calls for a narrow, elongated region joining at least two others.
    dims = np.sort(np.array(cv2.minAreaRect(hull.astype(np.float32))[1]) * resolution)
    aspect = dims[1] / max(resolution, dims[0])
    if 0.60 <= dims[0] <= 2.2 and aspect >= 2.25 and len(neighbors) >= 2:
        scores["hallway"] = 3.4
        evidence["hallway"] = [
            {
                "width_m": round(float(dims[0]), 2),
                "aspect": round(float(aspect), 1),
                "adjoining_regions": sorted(neighbors),
            }
        ]
    ranked = sorted(scores, key=scores.get, reverse=True)
    if not ranked:
        return "unknown", "No localized room-specific landmarks or corridor geometry yet.", []
    best = ranked[0]
    margin = scores[best] - (scores[ranked[1]] if len(ranked) > 1 else 0.0)
    winner = evidence[best]
    detail = ", ".join(
        (f"{e['cue']} in {e['specific_views']} of {e['views']} views "
         f"with {e['supporting_cue']} at the same location"
         if "supporting_cue" in e else
         f"{e['cue']} in {e['views']} camera view{'s' if e['views'] != 1 else ''}")
        for e in winner
        if "cue" in e
    )
    if best == "hallway":
        detail = (
            f"{dims[0]:.1f} m wide, {aspect:.1f} times as long, adjoining {len(neighbors)} regions"
        )
    if scores[best] < 1.45 or margin < 0.4:
        competing = (
            f" Evidence also supports the {ranked[1]}." if len(ranked) > 1 and margin < 0.4 else ""
        )
        return (
            "unknown",
            f"Cues are insufficient or ambiguous. Observed {detail}.{competing}",
            winner,
        )
    return best, detail + ".", winner


class RoomMapper:
    """Match region IDs over time; restore previously inferred outlines in the same map frame."""

    def __init__(self, previous_snapshot=None):
        self._previous = (previous_snapshot or {}).get("rooms", [])
        self._labels = None
        self._next_id = max((r["id"] for r in self._previous), default=0) + 1
        self._origin = self._resolution = None
        self._doors = []
        self._anchors = {r["id"]: r for r in self._previous}

    def region_at(self, xy):
        if self._labels is None:
            return None
        x, y = np.floor((np.asarray(xy)[:2] - self._origin) / self._resolution).astype(int)
        h, w = self._labels.shape
        if x < 0 or x >= w or y < 0 or y >= h:
            return None
        if self._labels[y, x]:
            return int(self._labels[y, x])
        # Project a furniture observation to the nearest observed floor. When two
        # distinct rooms are nearly equidistant, keep the assignment unresolved.
        radius = math.ceil(1.0 / self._resolution)
        x0, y0 = max(0, x - radius), max(0, y - radius)
        nearby = self._labels[y0 : y + radius + 1, x0 : x + radius + 1]
        ys, xs = np.nonzero(nearby)
        if not len(xs):
            return None
        d2 = ((xs + x0 - x) ** 2 + (ys + y0 - y) ** 2) * self._resolution**2
        best = np.argmin(d2)
        if d2[best] > 1.0:
            return None
        region = nearby[ys[best], xs[best]]
        other = d2[nearby[ys, xs] != region]
        if len(other) and math.sqrt(float(other.min())) < math.sqrt(float(d2[best])) + 0.12:
            return None
        return int(region)

    def update(self, grid, origin, resolution, tracks):
        grid = np.asarray(grid)
        origin = np.asarray(origin, dtype=float)[:2]
        old_doors = [(door - origin) / resolution - 0.5 for door in self._doors]
        components = regions_from_grid(grid, resolution, old_doors)
        last = {room["id"]: room for room in self._previous}
        stale = self._anchors.keys() - last.keys()
        if (
            self._labels is None
            or self._labels.shape != grid.shape
            or resolution != self._resolution
            or not np.array_equal(origin, self._origin)
        ):
            previous = np.zeros(grid.shape, np.int32)
            recover = self._anchors.keys()
        else:
            previous = self._labels.copy() if stale else self._labels
            recover = stale
        # A room can disappear into its neighbor for one scan. Overlay its last
        # distinct outline on the previous identity grid before matching. These
        # anchors can assign IDs only to newly observed, independently segmented floor.
        for rid in recover:
            polygon = np.rint(
                (np.asarray(self._anchors[rid]["outline_xy"]) - origin) / resolution - 0.5
            ).astype(np.int32)
            if len(polygon) >= 3:
                cv2.fillPoly(previous, [polygon], int(rid))
        mask = (components > 0) & (previous > 0)
        pairs, counts = np.unique(
            np.stack((components[mask], previous[mask]), axis=1), axis=0, return_counts=True
        )
        ids, used = {}, set()
        for pos in np.argsort(-counts):
            new, old = map(int, pairs[pos])
            if counts[pos] * resolution**2 >= 0.5 and new not in ids and old not in used:
                ids[new] = old
                used.add(old)
        lut = np.zeros(int(components.max()) + 1, np.int32)
        for new in set(np.unique(components)) - {0}:
            if new not in ids:
                ids[new] = self._next_id
                self._next_id += 1
            lut[new] = ids[new]
        self._labels, self._origin, self._resolution = lut[components], origin.copy(), resolution
        self._doors = [
            origin + (door + 0.5) * resolution
            for door in doorway_segments(self._labels, resolution)
        ]
        observations = defaultdict(list)
        for track in tracks:
            if track["label"].lower().strip() not in CUE_BY_LABEL:
                continue
            rid = self.region_at(track["position_m"])
            if rid:
                observations[rid].append(track)
        rooms, events = [], []
        for rid in sorted(ids.values()):
            ys, xs = np.where(self._labels == rid)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            roi = self._labels[y0:y1, x0:x1]
            contours, _ = cv2.findContours(
                np.uint8(roi == rid), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            hull = cv2.approxPolyDP(contour, max(1.0, 0.075 / resolution), True).reshape(-1, 2) + [
                x0,
                y0,
            ]
            if len(hull) < 3:
                continue
            dist = (xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2
            middle = np.argmin(dist)
            # Only adjoining floor cells belong to a passage. A thin wall can put
            # two regions centimeters apart while keeping them physically isolated.
            window = self._labels[max(0, y0 - 1) : y1 + 1, max(0, x0 - 1) : x1 + 1]
            touching = cv2.dilate(
                np.uint8(window == rid), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            ).astype(bool)
            neighbors = set(map(int, np.unique(window[touching]))) - {0, rid}
            label, reason, evidence = semantic_name(observations[rid], hull, resolution, neighbors)
            polygon = (origin + (hull + 0.5) * resolution).round(3).tolist()
            center = (
                (origin + (np.array([xs[middle], ys[middle]]) + 0.5) * resolution).round(3).tolist()
            )
            room = dict(
                id=rid,
                label=label,
                outline_xy=polygon,
                center_xy=center,
                reason=reason,
                evidence=evidence,
                area_m2=round(len(xs) * resolution**2, 2),
                neighbors=sorted(neighbors),
            )
            rooms.append(room)
            if rid not in self._anchors:
                events.append(f"Mapped Region {rid} from observed free space.")
            if label != last.get(rid, self._anchors.get(rid, {})).get("label", "unknown"):
                if label == "unknown":
                    events.append(f"Region {rid} is now unnamed. {reason}")
                else:
                    events.append(f"Region {rid} is likely the {label} based on {reason}")
        # A merged component contains the last center of a currently absent
        # neighbor. Keep its last separate outline until the boundary resolves.
        merged = {
            self.region_at(self._anchors[rid]["center_xy"])
            for rid in self._anchors.keys() - set(ids.values())
        }
        for room in rooms:
            if room["id"] not in merged or room["id"] not in self._anchors:
                self._anchors[room["id"]] = room
        self._previous = rooms
        return {"rooms": rooms, "events": events}
