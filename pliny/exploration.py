"""Empty-map exploration with wheel odometry and point-to-line lidar SLAM."""

from collections import deque
from heapq import heappush, heappop
from math import atan2, cos, sin, hypot, dist, ceil, sqrt, inf
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def _rot(a):
    return np.array([[cos(a), -sin(a)], [sin(a), cos(a)]])


def _wrap(a):
    return atan2(sin(a), cos(a))


def _path(free, start, goal, clearance):
    queue = [(dist(start, goal), 0.0, start)]
    cost, parent = {start: 0.0}, {}
    while queue:
        _, g, p = heappop(queue)
        if p == goal:
            route = [p]
            while p != start:
                p = parent[p]
                route.append(p)
            return route[::-1]
        if g != cost[p]:
            continue
        x, y = p
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < free.shape[1] and 0 <= ny < free.shape[0] and free[ny, nx]):
                continue
            if dx and dy and not (free[y, nx] and free[ny, x]):
                continue
            ng = g + (sqrt(2) if dx and dy else 1.0) * (
                1.0 + 0.18 / max(0.05, clearance[ny, nx] - 0.2)
            )
            if ng < cost.get((nx, ny), inf):
                cost[nx, ny], parent[nx, ny] = ng, p
                heappush(queue, (ng + hypot(nx - goal[0], ny - goal[1]), ng, (nx, ny)))
    return []


def _distances(reachable, seeds, resolution):
    """Four-connected travel distances respecting doors and occupied cells."""
    distances = np.full(reachable.shape, -1.0, dtype=float)
    queue = deque((x, y) for x, y in seeds if reachable[y, x])
    for x, y in queue:
        distances[y, x] = 0.0
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if (
                0 <= nx < reachable.shape[1]
                and 0 <= ny < reachable.shape[0]
                and reachable[ny, nx]
                and distances[ny, nx] < 0.0
            ):
                distances[ny, nx] = distances[y, x] + resolution
                queue.append((nx, ny))
    return distances


class FrontierExplorer:
    """Map coordinates originate at the robot's starting position and heading."""

    def __init__(self, resolution=0.08, radius=0.32, extent=25):
        if not 0 < radius < extent or resolution <= 0:
            raise ValueError("Invalid map geometry")
        self.resolution, self.radius = resolution, radius
        half = ceil(extent / resolution)
        self.origin = np.full(2, -half * resolution)
        self._odds = np.zeros((2 * half + 1, 2 * half + 1), np.int8)
        self.pose = np.zeros(3)
        self._odom = self._anchor = None
        self._surfaces = {}
        self._route, self._visited = [], []
        self._best, self._stale = inf, 0
        self._dirty = True
        self.reason, self.done = "exploring", False
        self.scans = self.matches = self.goals = 0
        self._travelled_cells = set()
        self._viewed_floor = set()
        self.viewpoint_goals = 0
        self._tight_route = False
        self._tight_goals = 0
        self._travel = 0.0
        self._escaping = 0
        self._rejected_scans = 0
        self._rejection_streak = 0

    @property
    def grid(self):
        return np.where(self._odds >= 3, 100, np.where(self._odds < 0, 0, -1)).astype(np.int8)

    def _cells(self, p):
        return np.floor((np.asarray(p) - self.origin) / self.resolution).astype(np.int32)

    def _xy(self, c):
        return self.origin + (np.array(c) + 0.5) * self.resolution

    def _match(self, points):
        if len(self._surfaces) < 12:
            return True
        if len(points) < 12:
            return False
        ref = np.array(list(self._surfaces.values()))
        tree = cKDTree(ref[:, :2])
        prior = self.pose.copy()

        def distances(pose):
            return tree.query(points @ _rot(pose[2]).T + pose[:2])[0]

        # Wheels may slip against a wall. Compare the wheel prediction and
        # a stationary-base hypothesis against previously mapped surfaces.
        seeds = [prior]
        if self._anchor is not None:
            seeds.extend([self._anchor, np.r_[self._anchor[:2], prior[2]]])
        estimate = min(seeds, key=lambda p: np.minimum(distances(p), 0.18).mean()).copy()
        estimate[2] = prior[2] + _wrap(estimate[2] - prior[2])
        for _ in range(6):
            rot = points @ _rot(estimate[2]).T
            xy = rot + estimate[:2]
            d, idx = tree.query(xy)
            good = d < 0.22
            if good.sum() < max(12, 0.20 * len(points)):
                return False
            target = ref[idx[good]]
            normal = target[:, 2:]
            residual = ((xy[good] - target[:, :2]) * normal).sum(axis=1)
            jac = np.column_stack(
                (normal, rot[good, 0] * normal[:, 1] - rot[good, 1] * normal[:, 0])
            )
            weight = np.minimum(1.0, 0.035 / np.maximum(abs(residual), 1e-6))
            reg = np.diag([3.0, 3.0, 8.0])
            delta = np.linalg.solve(
                jac.T @ (weight[:, None] * jac) + reg,
                -(jac.T @ (weight * residual) + reg @ (estimate - prior)),
            )
            estimate += np.clip(delta, [-0.045, -0.045, -0.04], [0.045, 0.045, 0.04])
            if np.linalg.norm(delta) < 0.001:
                break
        # Gate on consensus and geometric fit before either the pose or map
        # is committed. Weak partial matches must not reinforce a false wall.
        fitted = distances(estimate)
        inliers = fitted < 0.10
        if (
            np.count_nonzero(inliers) < max(12, 0.25 * len(points))
            or np.median(fitted[inliers]) > 0.065
            or dist(estimate[:2], prior[:2]) > 0.16
            or abs(_wrap(estimate[2] - prior[2])) > 0.18
        ):
            return False
        self.pose[:] = estimate
        self.matches += 1
        return True

    def observe(self, odom, points, hits, origin=(0.0, 0.0)):
        """Update from accumulated wheel odometry and base-frame scan endpoints."""
        odom = np.asarray(odom, float)
        points, hits = np.asarray(points, float), np.asarray(hits, bool)
        if odom.shape != (3,) or not np.all(np.isfinite(odom)):
            raise ValueError("Invalid odometry")
        if points.shape != (len(hits), 2) or not np.all(np.isfinite(points)):
            raise ValueError("Invalid laser endpoints")
        if self._odom is not None:
            self.pose[:2] += _rot(self.pose[2] - self._odom[2]) @ (odom[:2] - self._odom[:2])
            self.pose[2] = _wrap(self.pose[2] + odom[2] - self._odom[2])
        self._odom = odom.copy()
        if len(points) < 8:
            return
        if (
            self._anchor is not None
            and dist(self.pose[:2], self._anchor[:2]) < 0.075
            and abs(_wrap(self.pose[2] - self._anchor[2])) < 0.12
        ):
            return
        if not self._match(points[hits]):
            self._rejected_scans += 1
            self._rejection_streak += 1
            if self._rejection_streak >= 4:
                self.reason, self.done = "localization_lost", True
            return
        self._rejection_streak = 0
        angles = np.arctan2(points[:, 1] - origin[1], points[:, 0] - origin[0])
        order = np.argsort(angles)
        angles, points, hits = angles[order], points[order], hits[order]
        before, after = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
        a, b = points - before, after - points
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        use = hits & np.roll(hits, 1) & np.roll(hits, -1) & (la < 0.45) & (lb < 0.45)
        use &= ((a * b).sum(axis=1) > 0.85 * la * lb) & (la > 0.004) & (lb > 0.004)
        rot = _rot(self.pose[2])
        xy = points @ rot.T + self.pose[:2]
        tangent = (a + b)[use] @ rot.T
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        for cell, p, t in zip(self._cells(xy[use]), xy[use], tangent):
            self._surfaces.setdefault(tuple(cell), (p[0], p[1], -t[1], t[0]))
        start = self._cells(rot @ origin + self.pose[:2])
        end = self._cells(xy)
        low = np.maximum(np.minimum(end.min(axis=0), start) - 2, 0)
        high = np.minimum(np.maximum(end.max(axis=0), start) + 3, self._odds.shape[::-1])
        if (high <= low).any():
            raise ValueError("Scan outside map buffer")
        area = self._odds[low[1] : high[1], low[0] : high[0]]
        free, occupied = np.zeros(area.shape, np.uint8), np.zeros(area.shape, np.uint8)
        s, ep = start - low, end - low
        # Fill short chords between adjacent rays, avoiding range discontinuities.
        for i, p in enumerate(ep):
            if (angles[i] - angles[i - 1]) % (2 * np.pi) < 0.08 and dist(
                points[i], points[i - 1]
            ) < 0.50:
                cv2.fillConvexPoly(free, np.array([s, ep[i - 1], p], np.int32), 1)
            else:
                cv2.line(free, tuple(s), tuple(p), 1)
        for p in ep[hits]:
            cv2.circle(occupied, tuple(p), 0, 1, -1)
        cv2.circle(
            free,
            tuple(self._cells(self.pose[:2]) - low),
            max(1, int(0.16 / self.resolution)),
            1,
            -1,
        )
        area[:] = np.clip(
            area.astype(np.int16) + np.where(occupied, 6, -2 * free.astype(np.int16)), -15, 15
        )
        self.scans += 1
        if self._anchor is not None:
            self._travel += dist(self.pose[:2], self._anchor[:2])
        self._travelled_cells.add(tuple(self._cells(self.pose[:2])))
        self._anchor = self.pose.copy()
        self._dirty = True

    def observe_floor(self, depth, intrinsics, base_from_camera):
        """Record nearby floor actually visible to the camera for selecting future views."""
        v, u = np.mgrid[0 : depth.shape[0] : 24, 0 : depth.shape[1] : 24]
        z = depth[v, u]
        valid = np.isfinite(z) & (z > 0.18) & (z < 2.5)
        rays = (
            np.column_stack((u[valid], v[valid], np.ones(valid.sum())))
            @ np.linalg.inv(intrinsics).T
        )
        points = (rays * z[valid, None]) @ base_from_camera[:3, :3].T + base_from_camera[:3, 3]
        floor = points[np.abs(points[:, 2]) <= 0.08, :2]
        cells = self._cells(floor @ _rot(self.pose[2]).T + self.pose[:2])
        valid = np.all((cells >= 0) & (cells < np.array(self._odds.shape[::-1])), axis=1)
        self._viewed_floor.update(map(tuple, cells[valid]))

    def _choose(self):
        start = tuple(self._cells(self.pose[:2]))
        if not (
            0 <= start[1] < self._safe.shape[0]
            and 0 <= start[0] < self._safe.shape[1]
            and self._safe[start[1], start[0]]
        ):
            self.reason = "insufficient_start_clearance"
            return False
        labels, _ = ndimage.label(self._safe)
        reachable = labels == labels[start[1], start[0]]
        unknown = (self.grid < 0).astype(np.uint8)
        unknown = cv2.morphologyEx(unknown, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        frontier = (reachable & (cv2.dilate(unknown, np.ones((5, 5), np.uint8)) > 0)).astype(
            np.uint8
        )
        for pt in self._visited:
            cv2.circle(frontier, tuple(self._cells(pt)), ceil(0.48 / self.resolution), 0, -1)
        clusters, _ = ndimage.label(frontier, np.ones((3, 3)))
        choices = []
        for label, box in enumerate(ndimage.find_objects(clusters), 1):
            yy, xx = np.nonzero(clusters[box] == label)
            if len(xx) * self.resolution < 0.48:
                continue
            xx, yy = xx + box[1].start, yy + box[0].start
            idx = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
            target = int(xx[idx]), int(yy[idx])
            choices.append((dist(start, target) / min(2.0, sqrt(len(xx) / 8)), target))
        for _, target in sorted(choices):
            path = _path(reachable, start, target, self._clearance)
            if path:
                self._route = [self._xy(p) for p in path]
                self._best, self._stale = inf, 0
                self.goals += 1
                return True
        # A lidar scan can see all the way across an unvisited room. Inspect
        # the interior for camera coverage even if it generated no frontier.
        # Graph distance measures travel through doorways: a desk just across
        # a wall is not inspected by a robot that passed it in the hallway.
        separation = _distances(
            reachable, self._travelled_cells | self._viewed_floor, self.resolution
        )
        eligible = reachable & (self._clearance > self.radius + 0.15) & (separation > 2.0)
        if self._visited:
            allowed = eligible.astype(np.uint8)
            for pt in self._visited:
                cv2.circle(allowed, tuple(self._cells(pt)), ceil(0.48 / self.resolution), 0, -1)
            eligible = allowed.astype(bool)
        if np.any(eligible):
            # Within each patch favor a deep, unobstructed view. Compare those
            # views by expected new coverage per metre of travel so the robot
            # finishes a nearby room before crossing the house again.
            travel = _distances(reachable, [start], self.resolution)
            gain = np.where(
                eligible, np.minimum(separation, 4.0) + 0.2 * np.minimum(self._clearance, 1.0), 0.0
            )
            half = ceil(0.6 / self.resolution)
            peaks = gain >= ndimage.maximum_filter(gain, size=2 * half + 1)
            score = np.where(eligible & peaks, gain / (1.0 + 0.45 * np.maximum(0.0, travel)), 0.0)
            y, x = np.unravel_index(np.argmax(score), score.shape)
            path = _path(reachable, start, (int(x), int(y)), self._clearance)
            if path:
                self._route = [self._xy(p) for p in path]
                self._best, self._stale = inf, 0
                self.viewpoint_goals += 1
                return True
        self.reason = "no_reachable_frontiers"
        return False

    def _escape(self, x, y):
        """Retreat from newly observed obstacles along increasing clearance."""
        if self._route:
            self._visited.append(self._route[-1])
            self._route = []
        self._escaping += 1
        if self._escaping > 32:
            self.done, self.reason = True, "clearance_recovery_stalled"
            return 0.0, 0.0
        grid = self.grid
        # The raster distance at a cell centre can dip across a cell boundary
        # even when the moving robot is increasing its physical clearance.
        # Evaluate continuous candidate segments against observed obstacles.
        pad = ceil((self.radius + 0.7) / self.resolution)
        left, bottom = max(0, x - pad), max(0, y - pad)
        oy, ox = np.where(grid[bottom : y + pad + 1, left : x + pad + 1] == 100)
        if not len(ox):
            self.done, self.reason = True, "no_safe_recovery"
            return 0.0, 0.0
        obstacles = cKDTree(self._xy(np.column_stack([ox + left, oy + bottom])))
        choices = []
        headings = np.r_[
            self.pose[2], self.pose[2] + np.pi, np.linspace(-np.pi, np.pi, 48, endpoint=False)
        ]
        for heading in headings:
            direction = np.array([cos(heading), sin(heading)])
            segment = self.pose[:2] + np.linspace(0.0, 0.38, 17)[:, None] * direction
            cx, cy = self._cells(segment).T
            if min(cx) < 0 or min(cy) < 0 or max(cx) >= grid.shape[1] or max(cy) >= grid.shape[0]:
                continue
            levels = obstacles.query(segment)[0]
            err = _wrap(heading - self.pose[2])
            reverse = abs(err) > np.pi / 2
            err = _wrap(err + np.pi) if reverse else err
            # Test shorter retreats too: an obstacle farther along the ray
            # must not invalidate a short corridor to a local safe position.
            for end in (8, 12, 16):
                if (
                    np.any(grid[cy[: end + 1], cx[: end + 1]] != 0)
                    or levels[: end + 1].min() < levels[0] - 0.004
                ):
                    continue
                gain = levels[end] - levels[0]
                if gain >= 0.035:
                    value = min(levels[end], self.radius + 0.085) - 0.22 * abs(err)
                    choices.append((value, err, reverse))
        if not choices:
            self.done, self.reason = True, "no_safe_recovery"
            return 0.0, 0.0
        _, err, reverse = max(choices)
        speed = (-0.065 if reverse else 0.065) if abs(err) < 0.28 else 0.0
        return speed, float(np.clip(1.6 * err, -0.45, 0.45))

    def command(self):
        if not self.scans or self.done:
            return 0.0, 0.0
        if self._dirty:
            grid = self.grid
            clearance = cv2.distanceTransform((grid != 100).astype(np.uint8), cv2.DIST_L2, 5)
            self._clearance = clearance * self.resolution
            self._preferred = (grid == 0) & (self._clearance > self.radius + 0.065)
            self._physical = (grid == 0) & (self._clearance >= self.radius - 1e-6)
            self._safe = self._physical if self._tight_route else self._preferred
            self._dirty = False
        xy = self.pose[:2]
        x, y = self._cells(xy)
        if not (0 <= x < self._safe.shape[1] and 0 <= y < self._safe.shape[0]):
            self.done, self.reason = True, "map_extent_reached"
            return 0.0, 0.0
        if not self._safe[y, x]:
            return self._escape(x, y)
        self._escaping = 0
        if self._route:
            d = dist(xy, self._route[-1])
            if d < self._best - 0.025:
                self._best, self._stale = d, 0
            else:
                self._stale += 1
            if d < 0.15 or self._stale > 50:
                self._visited.append(self._route[-1])
                self._route = []
        if not self._route:
            self._tight_route = not self._preferred[y, x]
            self._safe = self._physical if self._tight_route else self._preferred
            if not self._choose():
                self._safe = self._physical
                self._tight_route = True
                if not self._choose():
                    # A previously driven region disconnected by occupied cells
                    # may still have reachable viewpoints from its own side.
                    component, _ = ndimage.label(self._physical)
                    here = component[y, x]
                    groups = [component[ty, tx] for tx, ty in self._travelled_cells]
                    other = [g for g in groups if g > 0 and g != here]
                    if other and np.max(np.bincount(other)) > ceil(1.0 / self.resolution):
                        self.reason = "disconnected_from_previous_route"
                    self.done = True
                    return 0.0, 0.0
            self.reason = "exploring"
            if self._tight_route:
                self._tight_goals += 1
        for i in range(len(self._route) - 1, -1, -1):
            target = self._route[i]
            d = dist(xy, target)
            if not 0.035 < d <= 0.50:
                continue
            cells = self._cells(np.linspace(xy, target, ceil(2 * d / self.resolution) + 1))
            if not self._safe[cells[:, 1], cells[:, 0]].all():
                continue
            self._route = self._route[i:]
            error = _wrap(atan2(target[1] - xy[1], target[0] - xy[0]) - self.pose[2])
            cruise = 0.055 if self._clearance[y, x] < self.radius + 0.08 else 0.12
            return (cruise * cos(error) if abs(error) < 0.28 else 0.0), float(
                np.clip(1.6 * error, -0.60, 0.60)
            )
        if dist(xy, self._route[-1]) <= 0.15:
            self._visited.append(self._route[-1])
        self._route = []
        return 0.0, 0.0

    def stats(self):
        grid = self.grid
        return {
            "scans": self.scans,
            "matched_scans": self.matches,
            "rejected_scans": self._rejected_scans,
            "frontier_goals": self.goals,
            "inspection_goals": self.viewpoint_goals,
            "reduced_margin_goals": self._tight_goals,
            "camera_floor_cells": len(self._viewed_floor),
            "completed_or_rejected_goals": len(self._visited),
            "reason": self.reason,
            "estimated_distance_m": round(self._travel, 3),
            "free_cells": int((grid == 0).sum()),
            "occupied_cells": int((grid == 100).sum()),
            "pose_source": "wheel odometry + lidar scan-to-map ICP",
        }

    def save(self, path):
        path = Path(path)
        grid = self.grid
        pixels = np.where(grid == 100, 0, np.where(grid == 0, 254, 205)).astype(np.uint8)
        if not cv2.imwrite(str(path / "map.pgm"), np.flipud(pixels)):
            raise OSError("Failed to write map")
        (path / "map.yaml").write_text(
            "image: map.pgm\nmode: trinary\n"
            f"resolution: {self.resolution}\norigin: [{self.origin[0]}, {self.origin[1]}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
        )
        return self.stats()
