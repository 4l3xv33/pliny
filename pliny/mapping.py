"""A 2-D occupancy map from Stretch's simulated lidar and known simulator pose."""

from math import atan2, cos, dist, floor, sin
from pathlib import Path

import numpy as np


def _ray_cells(start, end):
    """Trace an integer grid line, including endpoints."""
    x, y = start
    ex, ey = end
    dx, dy = abs(ex - x), -abs(ey - y)
    sx, sy = (1 if x < ex else -1), (1 if y < ey else -1)
    error = dx + dy
    while True:
        yield x, y
        if (x, y) == end:
            break
        twice = 2 * error
        if twice >= dy:
            error += dy
            x += sx
        if twice <= dx:
            error += dx
            y += sy


class OccupancyGrid:
    def __init__(self, resolution=.08):
        self.resolution = float(resolution)
        if not np.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("Grid resolution must be finite and positive")
        self.evidence = {}
        self.scans = 0

    def integrate(self, origin_xy, endpoint_xy, hits):
        """Each laser beam clears traversed cells and may mark a hit at its end."""
        origin = tuple(floor(axis/self.resolution) for axis in origin_xy)
        clear, occupied = set(), set()
        for endpoint, hit in zip(endpoint_xy, hits, strict=True):
            end = tuple(floor(axis/self.resolution) for axis in endpoint)
            clear.update(_ray_cells(origin, end))
            if hit:
                occupied.add(end)
        for cell in clear - occupied:
            self.evidence[cell] = max(-12, self.evidence.get(cell, 0) - 2)
        for cell in occupied:
            self.evidence[cell] = min(12, self.evidence.get(cell, 0) + 5)
        self.scans += 1

    def save(self, output):
        if not self.evidence:
            raise ValueError("No lidar samples were integrated")
        x, y = zip(*self.evidence)
        xmin, ymin, xmax, ymax = min(x)-1, min(y)-1, max(x)+1, max(y)+1
        image = np.full((ymax-ymin+1, xmax-xmin+1), 205, dtype=np.uint8)
        for (x, y), evidence in self.evidence.items():
            if evidence <= -2:
                image[ymax-y, x-xmin] = 254
            elif evidence >= 3:
                image[ymax-y, x-xmin] = 0
        root = Path(output)
        with (root/"map.pgm").open("wb") as stream:
            stream.write(f"P5\n{image.shape[1]} {image.shape[0]}\n255\n".encode("ascii"))
            stream.write(image.tobytes())
        (root/"map.yaml").write_text(
            "image: map.pgm\nmode: trinary\n"
            f"resolution: {self.resolution:g}\n"
            f"origin: [{xmin*self.resolution:.6f}, {ymin*self.resolution:.6f}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n", encoding="utf-8"
        )
        return {"scans": self.scans, "resolution_m": self.resolution,
                "free_cells": int((image == 254).sum()), "occupied_cells": int((image == 0).sum()),
                "pose_source": "MuJoCo laser site pose", "map": "map.yaml"}


class StretchMapper(OccupancyGrid):
    """Sample alternate rays in the course Stretch's 360-beam, 10 m base scanner."""
    def __init__(self, model, resolution=.08):
        super().__init__(resolution)
        self.model = model
        ids = [i for i in range(model.nsensor)
               if (model.sensor(i).name or "").startswith("base_lidar")]
        if not ids:
            raise ValueError("Stretch base lidar rangefinders are missing")
        ids = np.array(ids[::2])
        self.addresses = model.sensor_adr[ids]
        self.sites = model.sensor_objid[ids]
        self.cutoffs = model.sensor_cutoff[ids]
        self.laser_body = int(model.site_bodyid[self.sites[0]])
        self.robot_root = int(model.body_rootid[self.laser_body])
        self.last_pose = None

    def observe(self, data):
        import mujoco

        origin = data.site_xpos[self.sites[0]]
        # Rangefinders emit along their site's positive Z axis.
        rays = data.site_xmat[self.sites].reshape(-1, 3, 3)[:, :, 2].copy()
        yaw = atan2(rays[0, 1], rays[0, 0])
        if self.last_pose is not None:
            old_xy, old_yaw = self.last_pose
            delta = yaw - old_yaw
            if dist(old_xy, origin[:2]) < .32 and abs(atan2(sin(delta), cos(delta))) < .35:
                return
        ranges = data.sensordata[self.addresses]
        valid = np.isfinite(ranges) & ((ranges < 0) | (ranges >= .20))
        hit = (ranges >= 0) & (ranges < self.cutoffs)
        # Native ranges omit the laser's own body. Other links of the same
        # robot can occlude a beam. Check close returns and drop the entire
        # blocked ray instead of claiming to see through the chassis.
        near = np.flatnonzero(valid & hit & (ranges <= 1.7))
        if len(near):
            geoms = np.full(len(near), -1, dtype=np.int32)
            values = np.empty(len(near))
            mujoco.mj_multiRay(self.model, data, origin, rays[near].ravel(), None, True,
                               self.laser_body, geoms, values, len(near), 1.8)
            for index, geom in zip(near, geoms):
                if geom < 0 or self.model.body_rootid[self.model.geom_bodyid[geom]] == self.robot_root:
                    valid[index] = False
        if not np.any(valid):
            return
        lengths = np.where(hit, ranges, self.cutoffs)[valid]
        ends = origin[:2] + rays[valid, :2] * lengths[:, None]
        self.integrate(origin[:2], ends, hit[valid])
        self.last_pose = origin[:2].copy(), yaw
