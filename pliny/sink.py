"""Manipulate the free course jar at a known Stretch sink station in MuJoCo."""

import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from .assets import resolve_scene_assets
from .physics import KitchenPhysics
from .pipeline import run_request, write_json
from .planning import transition

SINK = "sink_left_group"
COUNTER = "counter_1_left_group"
DOCK = (3.205, -0.935, math.pi)
# The adjacent worktop and the open front half of the native basin.
COUNTER_TARGET = (3.79, -0.416, 0.920)
BASIN_TARGET = (3.22, -0.416, 0.734375)
STATIONS = {
    "kitchen-counter": ((3.775, -0.935, math.pi), COUNTER_TARGET, COUNTER + "_top_right_0"),
    "sink": (DOCK, BASIN_TARGET, SINK + "_bottom"),
}


def _model(scene):
    root = ET.parse(scene.with_name("large_house_minimal.xml")).getroot()
    full = ET.parse(scene).getroot()
    w = root.find("worldbody")
    w.remove(w.find("body[@name='kitchen_counter']"))
    # Transfer both fixtures rigidly; the cutout, basin bottom, rim and faucet
    # retain their course dimensions and original relative transform.
    for name, pos in [(SINK, "3 -.305 .96125"), (COUNTER, "3 -.325 .46")]:
        body = full.find(f".//worldbody/body[@name='{name}_main']")
        body.set("pos", pos)
        body.set("quat", "1 0 0 0")
        w.append(body)
    assets = root.find("asset")
    names = {e.get("name") for e in assets}
    needed = {e.get(k) for e in w.iter("geom") for k in ("mesh", "material")}
    needed.update(
        e.get("texture") for e in full.find("asset").findall("material") if e.get("name") in needed
    )
    assets.extend(
        e for e in full.find("asset") if e.get("name") in needed and e.get("name") not in names
    )
    resolve_scene_assets(root, scene)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class SinkPhysics(KitchenPhysics):
    def __init__(self, jar_start="counter"):
        scene = Path(
            os.environ.get("CS685_MATERIALS", Path.home() / "ament_ws/src/cs685_fall26_materials")
        )
        self.model = _model(scene / "casas/large_house/large_house.xml")
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self.stations = STATIONS
        self.station = {"sink": "sink", "counter": "kitchen-counter"}[jar_start]
        self.current_item_station = self.station
        self.held = False
        self.held_marker_height = None
        for name, coords in [
            ("base_link", self.stations[self.station][0]),
            (self.jar_body, self.stations[self.station][1]),
        ]:
            i = self.model.jnt_qposadr[self.model.body(name).jntadr[0]]
            self.data.qpos[i : i + 2] = coords[:2]
            if name == "base_link":
                if jar_start == "sink":
                    # Start at the measured settled retrieval dock after a counter-to-basin drive.
                    self.data.qpos[i : i + 2] = (3.215, -0.936)
                    yaw = -3.138
                    self.data.qpos[i + 3 : i + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                else:
                    self.data.qpos[i + 3 : i + 7] = [0, 0, 0, 1]
            else:
                if jar_start == "sink":
                    # Seed the loose jar on a viewable patch of the native basin bottom.
                    self.data.qpos[i : i + 2] = (3.227, -0.378)
                    yaw = -0.226
                    self.data.qpos[i + 3 : i + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                self.data.qpos[i + 2] = coords[2] + 0.032
        self.data.ctrl[:] = self.model.keyframe("home").ctrl
        for name, val in (
            ("lift", 1.06),
            ("wrist_pitch", -1.20),
            ("head_pan", -math.pi / 2),
            ("head_tilt", -0.75),
        ):
            self.data.joint("joint_" + name).qpos[0] = val
            self.data.actuator(name).ctrl[0] = val
        mujoco.mj_forward(self.model, self.data)
        self.motion(
            2,
            lift=0.97,
            wrist_pitch=-1.45,
            wrist_yaw=0,
            wrist_roll=0,
            arm=0,
            gripper=0.04,
            head_pan=-math.pi / 2,
            head_tilt=-0.75,
        )

    def motion(self, seconds, **targets):
        for k, v in targets.items():
            self.data.actuator(k).ctrl[0] = v
        old = self.model.opt.disableflags
        self.model.opt.disableflags = old | mujoco.mjtDisableBit.mjDSBL_SENSOR
        try:
            mujoco.mj_step(self.model, self.data, nstep=round(seconds / self.model.opt.timestep))
        finally:
            self.model.opt.disableflags = old
        mujoco.mj_forward(self.model, self.data)

    def _marker(self):
        from .perception import AmbiguousMarker, MarkerNotVisible, observe_station_marker

        try:
            return observe_station_marker(self)
        except AmbiguousMarker:
            raise
        except MarkerNotVisible:
            # At a grazing angle a tag on the basin floor can lose its short edge
            # at 640x480. Use the native head-camera size for a second scan.
            previous = self.renderer
            self.model.vis.global_.offwidth = 1280
            self.model.vis.global_.offheight = 960
            with mujoco.Renderer(self.model, height=960, width=1280) as camera:
                self.renderer = camera
                try:
                    return observe_station_marker(self)
                finally:
                    self.renderer = previous

    def _support_from_marker(self, marker):
        from .perception import jar_support

        return jar_support(
            marker,
            {
                "sink": ((3.037, -0.525, 0.72), (3.403, -0.085, BASIN_TARGET[2])),
                "kitchen-counter": ((3.459, -0.65, 0.89), (4.49, 0, 0.92)),
            },
        )

    def _aim(self, y, z):
        # Side-on dock aligns the arm rail with world Y. Servo on the measured
        # grasp frame to compensate for compliant wrist and telescoping joints.
        for _ in range(3):
            dy, dz = np.array([y, z]) - self.body_pos("link_grasp_center")[1:]
            arm = self.data.actuator("arm").ctrl[0] + dy
            lift = self.data.actuator("lift").ctrl[0] + dz
            self.motion(0.55, arm=float(np.clip(arm, 0, 0.5)), lift=float(np.clip(lift, 0, 1.08)))

    def _jar_bounds(self):
        body = self.model.body(self.jar_body)
        points = []
        for i in range(body.geomadr[0], body.geomadr[0] + body.geomnum[0]):
            mesh = self.model.geom_dataid[i]
            if self.model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH or not (
                self.model.geom_contype[i] or self.model.geom_conaffinity[i]
            ):
                continue
            begin = self.model.mesh_vertadr[mesh]
            vertices = self.model.mesh_vert[begin : begin + self.model.mesh_vertnum[mesh]]
            points.append(
                vertices @ self.data.geom_xmat[i].reshape(3, 3).T + self.data.geom_xpos[i]
            )
        vertices = np.vstack(points)
        return vertices.min(axis=0), vertices.max(axis=0)

    def _rim(self):
        return max(float(self.data.site(SINK + "_int_pz").xpos[2]), COUNTER_TARGET[2])

    def _sink_grasp(self, marker):
        initial = self.body_pos(self.jar_body)
        # Aim 7 mm below the jar center, which lies 28 mm below its lid marker.
        y, z = marker[1], marker[2] - 0.035
        self.motion(1.0, lift=1.08, wrist_pitch=-1.22, gripper=0.01)
        self._aim(y, 0.99)
        self._aim(y, z)
        self.motion(1.3, gripper=-0.04)
        if not self.grip_contact():
            raise RuntimeError("Both rubber fingertips must contact the jar before lifting")
        lift = self.data.joint("joint_lift").qpos[0]
        for dz in (0.01, 0.03, 0.06, 0.12, 0.25):
            self.motion(0.6, lift=min(1.08, lift + dz))
        self.motion(1.3, lift=1.08, wrist_pitch=-0.84)
        bottom, _ = self._jar_bounds()
        clearance = float(bottom[2] - self._rim())
        if self.carried() and clearance < 0.025:
            # A deeper grip can leave the base of the jar close to the rim at full
            # lift. Level the wrist slightly while holding the jar over the opening.
            self.motion(1.2, wrist_pitch=-0.64, lift=1.08)
            bottom, _ = self._jar_bounds()
            clearance = float(bottom[2] - self._rim())
        if not self.carried() or not self.grip_contact() or clearance <= 0.01:
            raise RuntimeError(
                f"Extraction failed: clearance {clearance:.3f}, contacts {self.contacts()}"
            )
        self.held = True
        self.current_item_station = None
        return {
            "verified": True,
            "marker_xyz_m": marker.tolist(),
            "bilateral_contact": True,
            "jar_lowest_z_m": float(bottom[2]),
            "rim_z_m": self._rim(),
            "rim_clearance_m": clearance,
            "lift_m": float(self.body_pos(self.jar_body)[2] - initial[2]),
        }

    def detect(self):
        return self._marker()

    infer_station = _support_from_marker

    def move(self, dest):
        from .drive import base_pose

        dock = self.stations[dest][0]
        start = base_pose(self)
        for extension in np.linspace(self.data.actuator("arm").length[0], 0.04, 20):
            self.motion(0.12, arm=float(extension))
            if self.held and not self.carried():
                raise RuntimeError(f"Jar lost while retracting: {self.contacts()}")
        try:
            for _ in range(140):
                gap = dock[0] - base_pose(self)[0]
                if abs(gap) < 0.012:
                    break
                speed = -math.copysign(min(5.0, max(1.8, abs(gap) * 44)), gap)
                self.motion(0.14, left_wheel_vel=speed, right_wheel_vel=speed)
                if self.held and not self.carried():
                    raise RuntimeError("Jar slipped during transfer between countertop and sink")
        finally:
            self.motion(0.4, left_wheel_vel=0, right_wheel_vel=0)
        actual = base_pose(self)
        if (
            math.dist(actual[:2], dock[:2]) > 0.045
            or abs(math.remainder(actual[2] - dock[2], 2 * math.pi)) > 0.07
        ):
            raise RuntimeError(f"Sink docking failed: {actual}")
        self.station = dest
        return {
            "verified": True,
            "travel_m": math.dist(start[:2], actual[:2]),
            "dock": list(actual),
        }

    def settled(self, station):
        p = self.body_pos(self.jar_body)
        speed = float(np.linalg.norm(self.data.body(self.jar_body).cvel[3:]))
        contacts = self.contacts()
        gripper_clear = all(
            self.model.body_rootid[self.model.body(b).id] != self.model.body("base_link").id
            for b, g in contacts
        )
        low, high = self._jar_bounds()
        if station == "sink":
            lo = self.data.site(SINK + "_int_p0").xpos
            xhi = self.data.site(SINK + "_int_px").xpos[0]
            yhi = self.data.site(SINK + "_int_py").xpos[1]
            inside = bool(
                low[0] >= lo[0]
                and low[1] >= lo[1]
                and high[0] <= xhi
                and high[1] <= yhi
                and high[2] < self._rim()
                and low[2] > lo[2] - 0.003
            )
            support = any(g == SINK + "_bottom" for _, g in contacts)
        else:
            # The request names the adjoining worktop. Verify the entire jar footprint
            # on that piece using its native rectangular surface dimensions.
            worktop = self.model.geom(COUNTER + "_top_right_visual")
            middle = self.data.geom_xpos[worktop.id, :2]
            half = worktop.size[:2]
            inside = bool(np.all(low[:2] >= middle - half) and np.all(high[:2] <= middle + half))
            support = any(g.startswith(COUNTER + "_top_right_") for _, g in contacts)
        return {
            "verified": bool(inside and support and gripper_clear and speed < 0.025),
            "station": station,
            "jar_xyz_m": p.tolist(),
            "jar_bounds_m": [low.tolist(), high.tolist()],
            "rim_z_m": self._rim(),
            "in_requested_region": inside,
            "support_contact": support,
            "contacts": sorted(contacts),
            "gripper_clear": gripper_clear,
            "jar_speed_m_s": speed,
        }

    def deposit(self, dest):
        if not self.carried():
            raise RuntimeError("No physically held jar to deposit")
        target = np.array(self.stations[dest][1])
        if dest == "sink":
            # Reach past the front lip so a nearly upright jar can descend onto the basin floor.
            target[1] += 0.06
        # Alignment feedback uses simulated jar pose, with the target taken from the native fixture.
        for _ in range(4):
            dy = target[1] - self.body_pos(self.jar_body)[1]
            self.motion(0.65, arm=float(np.clip(self.data.actuator("arm").ctrl[0] + dy, 0, 0.5)))
        if dest == "sink":
            # Tilt down over the opening. Compensate the reach change while the
            # jar is held so the wrist can descend without catching the front lip.
            for pitch in np.linspace(-0.2, -0.70, 18):
                dy = target[1] - self.body_pos(self.jar_body)[1]
                self.motion(
                    0.25,
                    wrist_pitch=float(pitch),
                    arm=float(np.clip(self.data.actuator("arm").ctrl[0] + dy, 0, 0.5)),
                )
                if not self.carried():
                    raise RuntimeError(
                        f"Jar lost during basin approach at pitch {pitch:.3f}: {self.contacts()}"
                    )
        desired_z = target[2] + 0.045 if dest == "sink" else target[2] + 0.03
        for _ in range(3):
            dz = desired_z - self.body_pos(self.jar_body)[2]
            self.motion(0.65, lift=float(np.clip(self.data.actuator("lift").ctrl[0] + dz, 0, 1.08)))
        before = self.body_pos(self.jar_body)
        before_low, before_high = self._jar_bounds()
        if dest == "sink" and before_high[2] >= self._rim():
            raise RuntimeError(
                f"Jar did not enter basin while held: bounds {before_low}, {before_high}"
            )
        if math.dist(before[:2], target[:2]) > 0.10 or (
            not self.grip_contact() and not self.carried()
        ):
            raise RuntimeError(
                f"Jar misaligned before release: {before}, contacts={self.contacts()}"
            )
        for aperture in np.linspace(self.data.actuator("gripper").ctrl[0], 0.04, 22):
            self.motion(0.07, gripper=float(aperture))
        self.motion(1.0)
        self.motion(1.2, lift=1.08)
        self.motion(1.1, arm=0)
        self.motion(1.0, lift=0.97, wrist_pitch=-1.45, wrist_yaw=0.0)
        result = self.settled(dest)
        if not result["verified"]:
            raise RuntimeError(f"Jar did not settle in {dest}: {result}")
        self.held = False
        self.current_item_station = dest
        return {
            **result,
            "before_release_xyz_m": before.tolist(),
            "lowest_point_above_support_at_release_m": float(before_low[2] - target[2]),
            "highest_point_relative_to_rim_at_release_m": float(before_high[2] - self._rim()),
            "upright_tilt_degrees": float(
                np.degrees(np.arccos(np.clip(self.data.body(self.jar_body).xmat[8], -1, 1)))
            ),
        }

    @property
    def world(self):
        return {
            "robot_at": self.station,
            "rooms": {"kitchen": {"delivery_surface": "kitchen-counter"}},
            "stations": {
                "kitchen-counter": {"kind": "surface", "room": "kitchen", "aliases": ["counter"]},
                "sink": {
                    "kind": "container",
                    "room": "kitchen",
                    "open": True,
                    "always_open": True,
                    "aliases": ["kitchen sink", "basin"],
                },
            },
            "items": {"jam-jar": {"at": self.current_item_station, "aliases": ["jar", "jam"]}},
            "holding": "jam-jar" if self.held else None,
            "connections": [["kitchen-counter", "sink"]],
        }

    def execute(self, action):
        transition(self.world, action)
        verb = action[0]
        if verb == "move":
            return self.move(action[2])
        if verb == "grab":
            if self.station == "sink":
                marker = self._marker()
                if self._support_from_marker(marker) != "sink":
                    raise RuntimeError("Jar marker is outside the sink")
                return self._sink_grasp(marker)
            self.motion(1.4, lift=1.08, arm=0, wrist_pitch=-1.22)
            self.motion(1.3, lift=1.08, wrist_pitch=-0.20)
            self.motion(1.2, lift=0.95, wrist_pitch=-0.20, gripper=0.04)
            return self.grasp()
        if verb in ("place_in", "place_on"):
            return self.deposit(action[2])
        raise ValueError(f"Unsupported sink action: {action}")

    def verify(self, goal):
        if goal[0] == "robot_carrying":
            low, _ = self._jar_bounds()
            return {
                "verified": bool(self.carried() and low[2] > self._rim()),
                "contacts": sorted(self.contacts()),
                "rim_clearance_m": float(low[2] - self._rim()),
            }
        if goal[0] in ("item_on", "item_in"):
            return self.settled(goal[2])
        raise ValueError(f"Unsupported sink goal: {goal}")


def run_sink_request(command, out, jar_start="counter", *, runner=run_request):
    sim = SinkPhysics(jar_start)
    try:
        marker = sim._marker()
        observed = sim._support_from_marker(marker)
        initial = sim.settled(observed)
        if not initial["verified"]:
            raise RuntimeError(f"Incorrect initial support: {initial}")
        sim.current_item_station = observed
        write_json(
            Path(out) / "discovery.json",
            {
                "jar_marker_xyz_m": marker.tolist(),
                "source": "Stretch head RGB-D; known basin and counter geometry",
                "initial_support": initial,
                "fixture": SINK + "_main",
            },
        )
        sim.save_views(out, "initial")
        report = runner(command, sim.world, out, backend=sim, on_event=print)
        sim.save_views(out, "final")
        return report
    finally:
        sim.close()
