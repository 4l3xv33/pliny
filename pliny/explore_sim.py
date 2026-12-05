"""MuJoCo sensor adapter and held-out furniture fixture for blind exploration.

Only observe(), step(), camera() and the fixed lidar calibration are policy inputs.
Scene construction and the post-run evaluation methods have privileged geometry.
"""

import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from scipy.spatial import cKDTree

from .assets import resolve_scene_assets
from .course_scene import load_course_scene
from .house import Box, FLOORS, HouseMap, _fixtures

# Test-fixture displacements, in simulator axes. These are never published.
_SHIFTS = {
    "apt_coffee_table": (-1.65, 0.80),
    "apt_sofa": (1.05, 0.18),
    "apt_nightstand": (-1.50, 0.08),
}
_ROOMS = {
    "kitchen": "floor_room_main",
    "hall": "apt_hall_floor",
    "bedroom": "apt_bedroom_floor",
    "living-room": "apt_living_floor",
}
LABEL_BODIES = {
    "jam_jar": "obj_main",
    "water_bottle": "distr_counter_main",
    "milk_container": "distr_cab_main",
}
_WHEEL_RADIUS, _TRACK = 0.0508, 0.3407


def _fmt(values):
    return " ".join(f"{value:.7g}" for value in values)


def _visual_copy(body, meshes):
    """Freeze a kitchen fixture and retain rendered primitives and selected meshes."""
    result = ET.Element(
        "body", {k: v for k, v in body.attrib.items() if k in {"pos", "quat", "euler"}}
    )
    for child in body:
        if child.tag == "body":
            sub = _visual_copy(child, meshes)
            if len(sub):
                result.append(sub)
        elif (
            child.tag == "geom"
            and child.get("group") == "1"
            and (meshes or "mesh" not in child.attrib)
        ):
            e = ET.SubElement(
                result,
                "geom",
                {
                    k: v
                    for k, v in child.attrib.items()
                    if k
                    in {
                        "pos",
                        "quat",
                        "euler",
                        "size",
                        "type",
                        "mesh",
                        "material",
                        "rgba",
                        "fromto",
                    }
                },
            )
            e.attrib.update(contype="0", conaffinity="0", group="1")
    return result


def _scene(layout):
    if layout not in {"original", "rearranged"}:
        raise ValueError("layout must be original or rearranged")
    folder = (
        Path(os.environ.get("CS685_MATERIALS", Path.home() / "ament_ws/src/cs685_fall26_materials"))
        / "casas/large_house"
    )
    source = folder / "large_house.xml"
    root = ET.parse(folder / "large_house_minimal.xml").getroot()
    root.set("model", f"PLINY furnished course apartment ({layout})")
    full = ET.parse(source).getroot()
    world, assets = root.find("worldbody"), root.find("asset")
    world.remove(world.find("geom[@name='kitchen_floor']"))
    original = _fixtures(source)
    shifts = _SHIFTS if layout == "rearranged" else {}
    fixtures = []
    kitchen = {b.get("name"): b for b in full.find("worldbody").findall("body")}
    mesh_fixtures = ("stove", "toaster", "stool", "sink", "dishwasher", "plant", "fridge", "oven")
    for f in original:
        offset = np.array([*shifts.get(f.name, (0.0, 0.0)), 0.0])
        fixtures.append(Box(f.name, f.low + offset, f.high + offset))
        if f.name.startswith("apt_"):
            continue
        visual = (
            _visual_copy(kitchen[f.name], f.name.startswith(mesh_fixtures))
            if f.name in kitchen
            else ()
        )
        if len(visual):
            world.append(visual)
        # Lightweight static collision hulls allow the course robot to run on a laptop.
        ET.SubElement(
            world,
            "geom",
            name="hull_" + f.name,
            type="box",
            pos=_fmt(f.center),
            size=_fmt((f.high - f.low) / 2),
            group="3" if len(visual) else "0",
            rgba="0 0 0 .001" if len(visual) else ".58 .55 .51 1",
        )
    for e in full.find("worldbody"):
        name = e.get("name", "")
        if not name.startswith("apt_"):
            continue
        if name in shifts:
            pos = np.fromstring(e.get("pos"), sep=" ")
            pos[:2] += shifts[name]
            e.set("pos", _fmt(pos))
        # The course colliders are solid volumes, though some modeled
        # furnishings have gaps in their decorative mesh (e.g. under the bed).
        # MuJoCo rangefinders skip exactly-zero-alpha geoms. Expose the
        # colliders to laser rangefinding, hide group 3 from the RGB-D camera.
        for geom in e.iter("geom"):
            if geom.get("group") == "3" and geom.get("rgba") == "0 0 0 0":
                geom.set("rgba", "0 0 0 .001")
        world.append(e)

    # Keep the loose items' original textured visuals, convex collision
    # meshes, and free joints separate from the static furniture hulls.
    for name in (LABEL_BODIES["water_bottle"], LABEL_BODIES["milk_container"]):
        world.append(kitchen[name])

    # Copy just the assets needed by these visuals. Use the original materials,
    # textures and furniture meshes from the furnished course apartment.
    known = {e.get("name") for e in assets}
    needed = {e.get(key) for e in world.iter("geom") for key in ("material", "mesh")}
    for material in full.find("asset").findall("material"):
        if material.get("name") in needed:
            needed.add(material.get("texture"))
    for e in full.find("asset"):
        if e.get("name") in needed and e.get("name") not in known:
            assets.append(e)
    for p in ((3.0, -8.6, 2.5), (3.0, -14.0, 2.6), (6.0, -8.8, 2.6)):
        ET.SubElement(
            world,
            "light",
            pos=_fmt(p),
            dir="0 0 -1",
            diffuse=".5 .5 .5",
            ambient=".15 .15 .15",
            castshadow="false",
        )
    resolve_scene_assets(root, source)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, HouseMap(fixtures), {f.name: f for f in original}


class ExploreSim:
    def __init__(self, layout="course", jar_marker=True):
        self.layout = layout
        if layout == "course":
            self.model, self.data = load_course_scene()
            course = Path(os.environ.get("CS685_MATERIALS", Path.home() / "ament_ws/src/cs685_fall26_materials"))
            fixtures = _fixtures(course / "casas/large_house/large_house.xml")
            self._house = HouseMap(fixtures)
            self._original = self._house.fixtures
        else:
            self.model, self._house, self._original = _scene(layout)
            self.data = mujoco.MjData(self.model)
        self.renderer = None
        self._base = self.model.body("base_link").id
        self._cam = self.model.camera("d435i_camera_rgb").id

        def address(body):
            return self.model.jnt_qposadr[self.model.body(body).jntadr[0]]

        base_q = address("base_link")
        self._support_offsets = {
            label: self._object_bottom_offset(body_name) for label, body_name in LABEL_BODIES.items()
        }
        self._marker_geoms = np.array(
            [i for i in range(self.model.ngeom) if self.model.geom(i).name.startswith("jam_aruco_")],
            dtype=int,
        )
        if layout != "course" or not jar_marker:
            self.set_jar_marker(jar_marker)
        if layout != "course":
            self.data.ctrl[:] = self.model.keyframe("home").ctrl
            self.data.qpos[base_q : base_q + 2] = (3.04, -6.65)
            self.data.qpos[base_q + 3 : base_q + 7] = (math.cos(-0.65), 0.0, 0.0, math.sin(-0.65))
            if layout == "rearranged":
                x, y, z = self._house.coffee_table
                self.place_recognition_object("jam_jar", x + 0.18, y + 0.10, z, yaw=-0.24587)
            island = self._house.fixtures["counter_1_front_group_main"]
            self.place_recognition_object("water_bottle", *island.center[:2], island.high[2])
            self.place_recognition_object("milk_container", 2.72, -0.45, 0.92)
        for name, val in (
            ("lift", 0.28),
            ("head_pan", 0.0),
            ("head_tilt", -0.26),
            ("wrist_pitch", -1.2),
            ("wrist_yaw", 1.5),
        ):
            if layout != "course":
                self.data.joint("joint_" + name).qpos[0] = val
            self.data.actuator(name).ctrl[0] = val
        mujoco.mj_forward(self.model, self.data)
        self._advance(1.0)
        self.odom = np.zeros(3)
        self._previous = self._encoders()
        self._start = self._truth()
        self._trace = [self._start.copy()]
        lidar = [
            i
            for i in range(self.model.nsensor)
            if self.model.sensor(i).name.startswith("base_lidar")
        ][::2]
        self._sites = self.model.sensor_objid[lidar]
        self._ranges = self.model.sensor_adr[lidar]
        self._maxima = self.model.sensor_cutoff[lidar]
        # Rigid scanner installation and beam directions, expressed in base coordinates.
        base = self.data.body("base_link")
        inv = base.xmat.reshape(3, 3).T
        self.lidar_origin = (inv @ (self.data.site_xpos[self._sites[0]] - base.xpos))[:2]
        self._dirs = self.data.site_xmat[self._sites].reshape(-1, 3, 3)[:, :, 2] @ inv.T
        # Raycast on an elevated copy of just the robot to measure which scanner
        # beams the stowed chassis blocks. The sensor adapter discards these rays.
        calib = mujoco.MjData(self.model)
        calib.qpos[:] = self.data.qpos
        calib.qpos[base_q + 2] += 30.0
        mujoco.mj_forward(self.model, calib)
        d = calib.sensordata[self._ranges]
        self._unblocked = ~((d >= 0.0) & (d <= 1.2))

    def _object_bottom_offset(self, body_name):
        """Distance from the upright body's origin to its lowest collision vertex."""
        body = self.model.body(body_name)
        bottoms = []
        for i in range(int(body.geomadr[0]), int(body.geomadr[0] + body.geomnum[0])):
            if not (self.model.geom_contype[i] or self.model.geom_conaffinity[i]):
                continue
            mesh = self.model.geom_dataid[i]
            first, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, self.model.geom_quat[i])
            vertices = self.model.mesh_vert[first : first + count]
            local_z = vertices @ rotation.reshape(3, 3)[2] + self.model.geom_pos[i, 2]
            bottoms.append(local_z.min())
        return float(-min(bottoms))

    def place_recognition_object(self, label, x, y, support_z, yaw=0.0):
        """Set a free object's upright pose at reset or during labeled data generation."""
        body = self.model.body(LABEL_BODIES[label])
        joint = body.jntadr[0]
        q = self.model.jnt_qposadr[joint]
        v = self.model.jnt_dofadr[joint]
        self.data.qpos[q : q + 3] = (x, y, support_z + self._support_offsets[label] + 0.0002)
        self.data.qpos[q + 3 : q + 7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        self.data.qvel[v : v + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def set_jar_marker(self, visible):
        """Toggle the course lid tag and its white backing as one visual fixture."""
        self.model.geom_rgba[self._marker_geoms, 3] = float(bool(visible))
        self.model.geom_group[self._marker_geoms] = 1 if visible else 5

    def _advance(self, seconds):
        flags = self.model.opt.disableflags
        self.model.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_SENSOR
        try:
            mujoco.mj_step(
                self.model, self.data, nstep=max(1, round(seconds / self.model.opt.timestep))
            )
        finally:
            self.model.opt.disableflags = flags
        mujoco.mj_forward(self.model, self.data)

    def _encoders(self):
        return np.array(
            [self.data.joint("joint_" + wheel + "_wheel").qpos[0] for wheel in ("left", "right")]
        )

    def step(self, v, w, dt=0.4):
        if not np.isfinite([v, w, dt]).all() or dt <= 0:
            raise ValueError("Expected finite velocities and a positive control interval")
        commands = 3.0 / _WHEEL_RADIUS * np.array([v - _TRACK * w / 2, v + _TRACK * w / 2])
        commands /= max(1.0, np.max(np.abs(commands)) / 6.0)
        for name, value in zip(("left_wheel_vel", "right_wheel_vel"), commands):
            self.data.actuator(name).ctrl[0] = value
        self._advance(dt)
        wheels = self._encoders()
        left, right = (wheels - self._previous) * _WHEEL_RADIUS
        self._previous = wheels
        turn, travel = (right - left) / _TRACK, (left + right) / 2
        middle = self.odom[2] + turn / 2
        self.odom += (
            travel * math.cos(middle) * np.sinc(turn / (2 * np.pi)),
            travel * math.sin(middle) * np.sinc(turn / (2 * np.pi)),
            turn,
        )
        self._trace.append(self._truth())

    def observe(self):
        ranges = self.data.sensordata[self._ranges]
        valid = self._unblocked & np.isfinite(ranges) & ((ranges < 0) | (ranges >= 0.14))
        hits = (ranges >= 0) & (ranges < self._maxima)
        lengths = np.where(hits, ranges, self._maxima)
        points = self.lidar_origin + self._dirs[valid, :2] * lengths[valid, None]
        return self.odom.copy(), points, hits[valid].copy()

    def camera(self, head_pan=None, head_tilt=-0.26):
        """Aligned RGB/axial depth, intrinsics, and optical-to-base transform."""
        if head_pan is not None:
            for name, val in (("head_pan", head_pan), ("head_tilt", head_tilt)):
                self.data.actuator(name).ctrl[0] = val
            self.step(0.0, 0.0, 1.0)
        if self.renderer is None:
            self.model.vis.global_.offwidth = 1280
            self.model.vis.global_.offheight = 960
            self.renderer = mujoco.Renderer(self.model, height=960, width=1280)
        opts = mujoco.MjvOption()
        opts.geomgroup[3] = 0
        opts.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.renderer.update_scene(self.data, camera=self._cam, scene_option=opts)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render()
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()
        base = self.data.body("base_link")
        local = base.xmat.reshape(3, 3).T
        opt = np.eye(4)
        opt[:3, :3] = (
            local @ self.data.cam_xmat[self._cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        )
        opt[:3, 3] = local @ (self.data.cam_xpos[self._cam] - base.xpos)
        h, w = depth.shape
        f = h * 0.5 / math.tan(math.radians(self.model.cam_fovy[self._cam]) * 0.5)
        # The Stretch head imager is mounted sideways. Rotate both aligned
        # images upright and rotate the optical basis and intrinsics with them.
        K = np.array([[f, 0, (h - 1) / 2], [0, f, (w - 1) / 2], [0, 0, 1]])
        opt[:3, :2] = np.column_stack((-opt[:3, 1], opt[:3, 0]))
        return np.rot90(rgb, -1).copy(), np.rot90(depth, -1).copy(), K, opt

    def _truth(self):
        base = self.data.body("base_link")
        rot = base.xmat.reshape(3, 3)
        return np.array([*base.xpos[:2], math.atan2(rot[1, 0], rot[0, 0])])

    def _map_xy(self, xy):
        c, s = np.cos(self._start[2]), np.sin(self._start[2])
        return (np.asarray(xy) - self._start[:2]) @ np.array([[c, -s], [s, c]])

    def evaluate(self):
        """Post-run evaluator. Output coordinates use the initial base xy/yaw frame."""
        trace = np.array(self._trace)
        visits = {}
        for room, key in _ROOMS.items():
            b = self._house.fixtures[key]
            visits[room] = bool(
                np.any(np.all((trace[:, :2] >= b.low[:2]) & (trace[:, :2] <= b.high[:2]), axis=1))
            )
        moved = {
            name: {
                "original_map_xy": self._map_xy(self._original[name].center[:2]).tolist(),
                "actual_map_xy": self._map_xy(self._house.fixtures[name].center[:2]).tolist(),
                "half_diagonal_m": float(
                    np.linalg.norm((self._original[name].high - self._original[name].low)[:2]) / 2
                ),
            }
            for name in _SHIFTS
        }
        return {
            "layout": self.layout,
            "visited": visits,
            "fixtures": moved,
            "jar_map_xy": self._map_xy(self.data.body("obj_main").xpos[:2]).tolist(),
            "true_path_map_xy": self._map_xy(trace[:, :2]).tolist(),
            "true_final_map_yaw": float(trace[-1, 2] - trace[0, 2]),
        }

    def coverage(self, known_xy, resolution):
        """Fraction of footprint-clear evaluation cells within one map cell of a known center."""
        h = self._house
        cells = np.argwhere(h.clearance >= 0.35)
        free = h.origin + cells * h.resolution
        tree = cKDTree(np.array(known_xy, dtype=float).reshape(-1, 2))
        observed = tree.query(self._map_xy(free))[0] <= resolution * math.sqrt(0.5) + 1e-8
        fractions = {}
        for room, key in _ROOMS.items():
            b = h.fixtures[key]
            mask = np.all((free >= b.low[:2]) & (free <= b.high[:2]), axis=1)
            fractions[room] = round(float(observed[mask].mean()), 4)
        return fractions

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
