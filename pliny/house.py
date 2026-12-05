"""Known-house navigation using static collision boxes from the instructor's MJCF.

The original jar, gripper and pickup countertop remain part of the instructor's
minimal scene. Furniture is represented by the envelope of its collision boxes.
This map is a prior for the known house, not an estimate from SLAM.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil, dist, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation


@dataclass
class Box:
    name: str
    low: np.ndarray
    high: np.ndarray

    @property
    def center(self):
        return (self.low + self.high) / 2


def _numbers(element, key, default):
    return np.fromstring(element.get(key, default), sep=" ")


def _rotation(element):
    if "quat" in element.attrib:
        w, x, y, z = _numbers(element, "quat", "")
        return Rotation.from_quat([x, y, z, w]).as_matrix()
    if "euler" in element.attrib:
        return Rotation.from_euler("XYZ", _numbers(element, "euler", "")).as_matrix()
    return np.eye(3)


def _boxes(element, origin, orientation):
    for child in element:
        if child.tag not in ("geom", "body"):
            continue
        center = origin + orientation @ _numbers(child, "pos", "0 0 0")
        axes = orientation @ _rotation(child)
        if child.tag == "body":
            yield from _boxes(child, center, axes)
        elif child.get("type") == "box" and (child.get("contype", "1"), child.get("conaffinity", "1")) != ("0", "0"):
            extent = np.abs(axes) @ _numbers(child, "size", "")
            yield Box(child.get("name"), center - extent, center + extent)


def _fixtures(source):
    world = ET.parse(source).getroot().find("worldbody")
    fixtures = []
    for body in world.findall("body"):
        name = body.get("name", "")
        if name in ("obj_main", "counter_main_main_group_main") or name.startswith(("distr_", "floor_backing", "left_eef", "right_eef")):
            continue
        boxes = list(_boxes(body, _numbers(body, "pos", "0 0 0"), _rotation(body)))
        if name != "floor_room_main":
            # RoboCasa parks disabled placeholder collision boxes ten metres up.
            boxes = [box for box in boxes if 0.025 < box.high[2] and box.low[2] < 1.45]
        if boxes:
            fixtures.append(Box(name, np.min([b.low for b in boxes], axis=0),
                                np.max([b.high for b in boxes], axis=0)))
    # Apartment walls, floors and nightstand are direct children of worldbody.
    direct = ET.Element("worldbody")
    direct.extend(world.findall("geom"))
    fixtures.extend(_boxes(direct, np.zeros(3), np.eye(3)))
    return fixtures


FLOORS = {"floor_room_main", "apt_hall_floor", "apt_living_floor", "apt_bedroom_floor"}


class HouseMap:
    def __init__(self, fixtures, resolution=0.1):
        self.fixtures = {f.name: f for f in fixtures}
        self.resolution = resolution
        floors = [f for f in fixtures if f.name in FLOORS]
        self.origin = np.min([f.low[:2] for f in floors], axis=0) - 2 * resolution
        stop = np.max([f.high[:2] for f in floors], axis=0) + 2 * resolution
        axes = [np.arange(start, end, resolution) for start, end in zip(self.origin, stop)]
        gx, gy = np.meshgrid(*axes, indexing="ij")
        floor = np.zeros(gx.shape, dtype=bool)
        occupied = np.zeros_like(floor)
        for f in fixtures:
            if f.name not in FLOORS and (f.high[2] < 0.03 or f.low[2] > 1.4):
                continue
            # Touching slabs may have a centimetre of seam in the visual model.
            # Inflate obstacles to cover even sub-cell wall thickness.
            padding = resolution / 2
            cells = ((gx >= f.low[0] - padding) & (gx <= f.high[0] + padding)
                     & (gy >= f.low[1] - padding) & (gy <= f.high[1] + padding))
            if f.name in FLOORS:
                floor |= cells
            else:
                occupied |= cells
        self.clearance = distance_transform_edt(floor & ~occupied) * resolution

    @property
    def coffee_table(self):
        f = self.fixtures["apt_coffee_table"]
        return (float(f.center[0]), float(f.center[1]), float(f.high[2]))

    def route(self, start_xy, end_xy, clearance=0.34):
        """A* over the inflated floor plan, then shorten collision-free segments."""
        if not np.isfinite(clearance) or clearance < 0:
            raise ValueError("clearance must be finite and nonnegative")
        traversable = self.clearance > clearance + self.resolution / 2

        def cell(point):
            point = np.asarray(point, dtype=float)
            if point.shape != (2,) or not np.all(np.isfinite(point)):
                raise ValueError("A waypoint requires two finite world coordinates")
            return tuple(np.rint((point - self.origin) / self.resolution).astype(int))

        def free(node):
            return all(0 <= i < n for i, n in zip(node, traversable.shape)) and traversable[node]

        def point(node):
            return tuple(float(x) for x in self.origin + np.asarray(node) * self.resolution)

        start, end = cell(start_xy), cell(end_xy)
        if not (free(start) and free(end)):
            raise ValueError(f"Station approach lacks {clearance:.2f} m clearance: {start_xy} to {end_xy}")
        frontier = [(dist(start, end), 0.0, start)]
        previous = {start: None}
        costs = {start: 0.0}
        while frontier:
            _, cost, here = heappop(frontier)
            if here == end:
                break
            if cost != costs[here]:
                continue
            x, y = here
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (-1, -1), (1, -1)):
                nxt = (x + dx, y + dy)
                if not free(nxt) or (dx and dy and not (free((x + dx, y)) and free((x, y + dy)))):
                    continue
                new_cost = cost + (sqrt(2) if dx and dy else 1)
                if new_cost < costs.get(nxt, float("inf")):
                    costs[nxt], previous[nxt] = new_cost, here
                    heappush(frontier, (new_cost + dist(nxt, end), new_cost, nxt))
        if end not in previous:
            raise ValueError("No traversable route between station approaches")
        nodes = []
        here = end
        while here is not None:
            nodes.append(point(here))
            here = previous[here]
        nodes.reverse()
        if len(nodes) == 1:
            return [tuple(start_xy), tuple(end_xy)]
        nodes[0], nodes[-1] = tuple(start_xy), tuple(end_xy)
        route = [nodes[0]]
        anchor = 0
        while anchor < len(nodes) - 1:
            for i in range(len(nodes) - 1, anchor, -1):
                count = max(2, ceil(dist(nodes[anchor], nodes[i]) / (self.resolution / 4)) + 1)
                samples = np.linspace(nodes[anchor], nodes[i], count)
                if all(free(cell(p)) for p in samples):
                    route.append(nodes[i])
                    anchor = i
                    break
            else:
                raise ValueError("Grid route has no clear continuous segment")
        return route


def add_house_geometry(minimal_root, full_path: Path):
    """Add low-memory scenery in memory. Return the same geometry as a navigation map."""
    fixtures = _fixtures(full_path)
    target = minimal_root.find("worldbody")
    floor = target.find("geom[@name='kitchen_floor']")
    if floor is not None:
        target.remove(floor)
    for f in fixtures:
        half_extent = (f.high - f.low) / 2
        name = f"house_{f.name}"
        ET.SubElement(target, "geom", {
            "name": name, "type": "box",
            "pos": " ".join(f"{x:.7f}" for x in f.center),
            "size": " ".join(f"{x:.7f}" for x in half_extent),
            "rgba": "0.58 0.58 0.55 1" if f.name in FLOORS else "0.53 0.43 0.34 1",
            "contype": "1", "conaffinity": "1",
        })
    counter = target.find("body[@name='kitchen_counter']")
    top = next(f for f in _boxes(counter, _numbers(counter, "pos", "0 0 0"), _rotation(counter))
               if f.name == "counter_top")
    return HouseMap([*fixtures, top])
