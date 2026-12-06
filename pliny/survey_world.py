"""Build a symbolic planning world from a PLINY survey in the robot's map frame."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np

from .planning import PlanningError, validate_world

# Labels describe candidate supports. Similar nearby patches can be different
# camera views of the same furniture. A cabinet label reveals no door state.
SUPPORTS = {
    "coffee table": "table",
    "dining table": "table",
    "table": "table",
    "kitchen island": "counter",
    "countertop": "counter",
    "counter": "counter",
    "desk": "desk",
    "nightstand": "nightstand",
    "night stand": "nightstand",
    "bedside table": "nightstand",
    "bed": "bed",
    "shelf": "shelf",
    "sink": "sink",
}
PREFERRED = {
    "living room": ("coffee table", "table", "desk"),
    "kitchen": ("kitchen island", "counter", "table"),
    "bedroom": ("nightstand", "desk", "table", "bed"),
}
ITEM_ALIASES = {
    "water-bottle": ["bottle", "bottle of water"],
    "milk-container": ["milk", "milk carton", "carton of milk"],
    "jam-jar": ["jar", "jam", "jar of jam"],
}


def _slug(label):
    token = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    return token if token and token[0].isalpha() else "region-" + token


def _unique(base, occupied):
    candidate = base
    n = 1
    while candidate in occupied:
        n += 1
        candidate = f"{base}-{n}"
    return candidate


def _room_at(xy, polygons):
    # Same 1 m furniture setback and 12 cm doorway ambiguity as RoomMapper.
    xy = tuple(map(float, xy[:2]))
    distances = sorted(
        (max(0.0, -cv2.pointPolygonTest(shape, xy, True)), room) for room, shape in polygons.items()
    )
    if not distances or distances[0][0] > 1:
        return None
    if len(distances) > 1 and distances[1][0] - distances[0][0] < 0.12:
        return None
    return distances[0][1]


def _top_patches(semantic):
    # A nearly level patch or box with a few centimetres of horizontal extent
    # is stronger support evidence than a labeled vertical face of a fixture.
    patches = defaultdict(list)
    if "frames" in semantic:
        bounds = (
            (pred["track"], pred["sample_bounds_m"])
            for frame in semantic["frames"]
            for pred in frame.get("predictions", [])
            if pred.get("label") in SUPPORTS and "track" in pred and "sample_bounds_m" in pred
        )
    else:
        bounds = (
            (i, sample) for i, track in enumerate(semantic["tracks"])
            if track["label"] in SUPPORTS for sample in track.get("sample_bounds_m", [])
        )
    for track_id, sample in bounds:
        low, high = np.asarray(sample, dtype=float)
        extent = high - low
        if max(extent[:2]) >= 0.08 and extent[2] <= 0.12 and 0.18 <= high[2] <= 1.5:
            patches[track_id].append([low.tolist(), high.tolist()])
    return patches


def _surface_stations(semantic, rooms, polygons):
    patches = _top_patches(semantic)
    observations = []
    for idx, track in enumerate(semantic["tracks"]):
        label = track["label"].lower().strip()
        pos = track["position_m"]
        family = SUPPORTS.get(label)
        if not family or track["max_confidence"] < 0.4 or not 0.18 <= pos[2] <= 1.5:
            continue
        room = _room_at(pos, polygons)
        if room is None:
            continue
        # Avoid substituting a bedroom synonym for an isolated bed prediction
        # in another room, a common false positive on low flat furniture.
        if family == "bed" and rooms[room]["label"] != "bedroom":
            continue
        observations.append((idx, track, room, family))
    # Start clusters at their most specific, strongest observation. Compare
    # with that fixed anchor so a chain of weak patches cannot join far tables.
    observations.sort(
        key=lambda obs: (
            obs[1]["label"] == obs[3],
            -len(obs[1]["views"]),
            -obs[1]["max_confidence"],
            *obs[1]["position_m"],
        )
    )
    stations = {}
    for idx, track, room, family in observations:
        pos, label = track["position_m"], track["label"].lower().strip()
        compatible = [
            (math.dist(pos[:2], node["position_m"][:2]), name)
            for name, node in stations.items()
            if node["room"] == room
            and node["family"] == family
            and abs(pos[2] - node["position_m"][2]) <= 0.2
        ]
        distance, name = min(compatible, default=(math.inf, ""))
        if distance > 0.90:
            name = _unique(_slug(label), stations)
            stations[name] = {
                "kind": "container" if family == "sink" else "surface",
                "family": family,
                "label": label,
                "room": room,
                "position_m": pos,
                "aliases": [],
                "track_ids": [],
                "views": [],
                "confidence": 0.0,
                "top_patches_m": [],
            }
            if family == "sink":
                stations[name].update(open=True, always_open=True)
        node = stations[name]
        aliases = [
            label,
            family,
            f"{rooms[room]['label']} {family}",
            f"{rooms[room]['label']} {label}",
        ]
        node["aliases"] = sorted(set(node["aliases"] + aliases))
        node["views"] = sorted(set(node["views"]) | set(track["views"]))
        node["confidence"] = max(node["confidence"], track["max_confidence"])
        node["track_ids"].append(idx)
        node["top_patches_m"].extend(patches[idx])
    return stations


def _pickup_support(pos, room, stations):
    # Measure the distance to the sampled bounds of a plausible support top.
    # The item position denotes a visible part of its body, above its support.
    choices = []
    for name, station in stations.items():
        if station["room"] != room or station["kind"] != "surface":
            continue
        for low, high in station["top_patches_m"]:
            horizontal = math.hypot(*[max(low[i] - pos[i], pos[i] - high[i], 0.0) for i in (0, 1)])
            vertical = pos[2] - high[2]
            if horizontal <= 0.22 and -0.03 <= vertical <= 0.32:
                choices.append((horizontal, abs(vertical), -len(station["views"]), name))
    if choices:
        horizontal, vertical, _, station = min(choices)
        return station, {
            "basis": "near measured horizontal patch",
            "horizontal_gap_m": round(horizontal, 3),
            "vertical_gap_m": round(vertical, 3),
        }
    return None, {"basis": "observed item position; supporting fixture unresolved"}


def _destination(room, stations):
    preferences = PREFERRED.get(room["label"], ())

    def rank(name):
        node = stations[name]
        matches = [
            i for i, label in enumerate(preferences) if label in (node["family"], node["label"])
        ]
        return (
            min(matches, default=len(preferences)),
            not bool(node["top_patches_m"]),
            -len(node["views"]),
            -node["confidence"],
            name,
        )

    choices = [
        name
        for name, node in stations.items()
        if node["room"] == room["id"] and node["kind"] == "surface"
    ]
    return min(choices, key=rank) if choices else None


def load_survey_world(path):
    """Read rooms.json and semantic-map.json from a survey directory or map.yaml path.

    The returned snapshot is suitable for symbolic planning. Intra-room moves,
    candidate supports, and reachability still require physical confirmation.
    """
    folder = Path(path).expanduser()
    if folder.is_file():
        folder = folder.parent
    snapshot = json.loads((folder / "rooms.json").read_text(encoding="utf-8"))
    semantic = json.loads((folder / "semantic-map.json").read_text(encoding="utf-8"))
    regions = sorted(snapshot["rooms"], key=lambda r: r["id"])
    counts = Counter(_slug(r["label"]) for r in regions)
    rooms, room_ids, polygons = {}, {}, {}
    for region in regions:
        label = region["label"]
        key = _slug(label)
        if counts[key] > 1 or label == "unknown":
            key += f"-{region['id']}"
        room_ids[region["id"]] = key
        rooms[key] = {
            "id": key,
            "label": label,
            "region_id": region["id"],
            "aliases": [label, f"region {region['id']}"],
            "waypoint": f"{key}-waypoint",
        }
        polygons[key] = np.array(region["outline_xy"], dtype=np.float32)
    start = _room_at((0.0, 0.0), polygons)
    if start is None:
        raise PlanningError("The survey does not place the map's starting pose in a mapped region.")
    stations = _surface_stations(semantic, rooms, polygons)
    for key, room in rooms.items():
        room["delivery_surface"] = _destination(room, stations)
        stations[room["waypoint"]] = {
            "kind": "waypoint",
            "room": key,
            "aliases": [f"{room['label']} waypoint"],
        }

    items = {}
    candidates = sorted(
        snapshot.get("household_item_candidates", []),
        key=lambda c: (-c["supporting_views"], c["label"], *c["position_m"]),
    )
    for candidate in candidates:
        room = room_ids.get(candidate["region_id"])
        if room is None:
            continue
        base = _slug(candidate["label"])
        item = _unique(base, items.keys() | stations.keys())
        support, evidence = _pickup_support(candidate["position_m"], room, stations)
        if support is None:
            support = _unique(f"{item}-pickup", stations)
            stations[support] = {
                "kind": "pickup",
                "room": room,
                "position_m": candidate["position_m"],
                "aliases": [f"{item.replace('-', ' ')} pickup site"],
            }
        items[item] = {
            "at": support,
            "aliases": [base.replace("-", " "), *ITEM_ALIASES.get(base, [])],
            "position_m": candidate["position_m"],
            "supporting_views": candidate["supporting_views"],
            "support_evidence": evidence,
        }

    connections = {
        (rooms[node["room"]]["waypoint"], name)
        for name, node in stations.items()
        if node["kind"] != "waypoint"
    }
    for region in regions:
        here = rooms[room_ids[region["id"]]]["waypoint"]
        for other in region["neighbors"]:
            if other in room_ids and other != region["id"]:
                connections.add(tuple(sorted((here, rooms[room_ids[other]]["waypoint"]))))
    world = {
        "rooms": rooms,
        "stations": stations,
        "items": items,
        "holding": None,
        "robot_at": rooms[start]["waypoint"],
        "connections": sorted(map(list, connections)),
        "source": {
            "kind": "survey",
            "frame": "map",
            "motion": "symbolic intra-region links and observed region adjacencies",
            "robot_start_xy": [0.0, 0.0],
            "physical_reachability_verified": False,
        },
    }
    validate_world(world)
    return world
