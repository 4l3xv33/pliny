"""Known docking station for the course lower cabinet and its passive hinged door."""

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from .assets import resolve_scene_assets
from .drive import base_pose, follow_route
from .physics import KitchenPhysics

FIXTURE = "stack_3_main_group_1"
JOINT = FIXTURE + "_rightdoorhinge"
HANDLE = FIXTURE + "_right_door_handle_handle"
SHELF = FIXTURE + "_shelf"
DOCK = (3.25, -1.48, math.pi)
COUNTER_JAR = (3.40, -0.48, 0.948)
SHELF_JAR = (3.40, -0.462, 0.409)


def build_cabinet_model(source):
    root = ET.parse(source.with_name("large_house_minimal.xml")).getroot()
    world = root.find("worldbody")
    counter = world.find("body[@name='kitchen_counter']")
    fixture = ET.parse(source).find(f".//body[@name='{FIXTURE}_main']")
    if fixture is None:
        raise ValueError(f"Course cabinet {FIXTURE} missing from {source}")
    # The minimal kitchen has one solid cabinet block. This native cabinet
    # occupies its right end. Preserve the block to the left of the fixture.
    block = counter.find("geom[@name='counter_base']")
    center = np.fromstring(block.get("pos"), sep=" ")
    half = np.fromstring(block.get("size"), sep=" ")
    origin = np.fromstring(counter.get("pos"), sep=" ")
    left_face = float(fixture.get("pos").split()[0]) - 0.5 - origin[0]
    left_end = center[0] - half[0]
    center[0], half[0] = (left_end + left_face) / 2, (left_face - left_end) / 2
    block.set("size", " ".join(map(str, half)))
    block.set("pos", " ".join(map(str, center)))
    # Render the original collision primitives, preserving their geometry and
    # native inertial properties without the full apartment's decorative assets.
    for body in fixture.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
                body.remove(geom)
            else:
                geom.attrib.pop("material", None)
                color = ".70 .53 .18 1" if "handle" in geom.get("name", "") else ".52 .42 .32 1"
                geom.set("rgba", color)
    world.append(fixture)
    resolve_scene_assets(root, source)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class CabinetPhysics(KitchenPhysics):
    def __init__(self, jar_start="counter", initial="closed"):
        if jar_start not in {"counter", "cabinet"} or initial not in {"open", "closed"}:
            raise ValueError("Unknown cabinet scene initial state")
        course = Path(
            os.environ.get("CS685_MATERIALS", Path.home() / "ament_ws/src/cs685_fall26_materials")
        )
        self.source = course / "casas/large_house/large_house.xml"
        self.model = build_cabinet_model(self.source)
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR
        self.data = mujoco.MjData(self.model)

        def address(body):
            return self.model.jnt_qposadr[self.model.body(body).jntadr[0]]

        base = address("base_link")
        self.data.qpos[base : base + 2] = DOCK[:2]
        self.data.qpos[base + 3 : base + 7] = [0, 0, 0, 1]
        jar = address(self.jar_body)
        self.data.qpos[jar : jar + 3] = COUNTER_JAR if jar_start == "counter" else SHELF_JAR
        self.data.ctrl[:] = self.model.keyframe("home").ctrl
        self.held = False
        self.held_marker_height = None
        self.renderer = None
        self.station = "kitchen-cabinet"
        self.current_item_station = "kitchen-counter" if jar_start == "counter" else self.station
        self.stations = {
            "kitchen-counter": ((3.40, DOCK[1], math.pi), (3.40, -0.48, 0.92), "counter_top"),
            "kitchen-cabinet": (DOCK, (3.40, -0.462, 0.38), SHELF),
        }
        self.motion(1.5, lift=0.8, arm=0, wrist_roll=0, wrist_yaw=0, wrist_pitch=0, gripper=0.02)
        self.discovery = {
            "fixture": FIXTURE,
            "joint": JOINT,
            "handle": HANDLE,
            "jar_start": jar_start,
        }
        if initial == "open":
            self.discovery["initialization"] = self.operate(True)

    def motion(self, seconds, **targets):
        for actuator, value in targets.items():
            self.data.actuator(actuator).ctrl[0] = value
        mujoco.mj_step(
            self.model, self.data, nstep=max(1, round(seconds / self.model.opt.timestep))
        )

    def door_angle(self):
        return float(self.data.joint(JOINT).qpos[0])

    def handle_contacts(self):
        gid = self.model.geom(HANDLE).id
        return {
            self.model.body(self.model.geom_bodyid[b if a == gid else a]).name
            for a, b in (c.geom for c in self.data.contact)
            if gid in (a, b)
        }

    def _track(self, target, yaw, seconds=0.12):
        """Servo grasp-center XYZ using wheels along X, arm along Y, and lift along Z."""
        error = np.asarray(target) - self.body_pos("link_grasp_center")
        baseyaw = base_pose(self)[2]
        v = -np.clip(2 * error[0], -0.095, 0.095)
        turn = np.clip(2 * math.remainder(math.pi - baseyaw, 2 * math.pi), -0.45, 0.45)
        self.motion(
            seconds,
            arm=float(np.clip(self.data.actuator("arm").length[0] + error[1], 0, 0.5)),
            lift=float(np.clip(self.data.joint("joint_lift").qpos[0] + error[2], 0, 1.08)),
            wrist_yaw=float(yaw),
            left_wheel_vel=(v - 0.17035 * turn) * 59.05,
            right_wheel_vel=(v + 0.17035 * turn) * 59.05,
        )

    def operate(self, opened):
        if self.held:
            raise RuntimeError("Release the jar before grasping the cabinet handle")
        x, y, _ = base_pose(self)
        navigation = None
        if abs(y - DOCK[1]) > 0.05:
            # The close approach to the interior is different from the wider
            # turning radius needed to swing the door. Back out with arm tucked.
            self.motion(1.5, arm=0, lift=0.85, wrist_roll=0, wrist_yaw=1.45, wrist_pitch=-0.6)
            navigation = follow_route(self, [(x, DOCK[1])], math.pi)
            # Approach the opened handle from the outer side of the door, with
            # the wrist still folded while the base moves past the leaf.
            if not opened:
                outside_x = self.data.geom(HANDLE).xpos[0] + 0.34
                for _ in range(160):
                    bx, _, yaw = base_pose(self)
                    delta = outside_x - bx
                    if abs(delta) < 0.006:
                        break
                    forward = -np.clip(1.3 * delta, -0.085, 0.085)
                    turn = np.clip(2 * math.remainder(math.pi - yaw, 2 * math.pi), -0.4, 0.4)
                    self.motion(
                        0.12,
                        left_wheel_vel=(forward - 0.17035 * turn) * 59.05,
                        right_wheel_vel=(forward + 0.17035 * turn) * 59.05,
                    )
                self.motion(0.3, left_wheel_vel=0, right_wheel_vel=0)
                navigation["handle_approach_base_xy_yaw"] = list(base_pose(self))
        before = self.door_angle()
        angle_goal = 1.32 if opened else 0.0
        origin = self.data.xanchor[self.model.joint(JOINT).id].copy()
        center = self.data.geom(HANDLE).xpos.copy()

        def rz(t):
            return np.array(
                [[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]]
            )

        offset = rz(-before) @ (center - origin)

        def pose(t, penetration):
            return origin + rz(t) @ (offset + [0, penetration, 0])

        self.motion(0.6, arm=0, gripper=0.035, wrist_yaw=before, wrist_pitch=0, wrist_roll=0)
        for penetration, steps in [(-0.09, 80), (0.045, 45)]:
            for _ in range(steps):
                self._track(pose(before, penetration), before)
        self.motion(0.35, left_wheel_vel=0, right_wheel_vel=0, gripper=0.010)
        for _ in range(15):
            self._track(pose(before, 0.042), before)
        self.motion(0.35, left_wheel_vel=0, right_wheel_vel=0, gripper=-0.007)
        self.motion(0.45, gripper=-0.026)
        start_contacts = self.handle_contacts()
        if not {"rubber_tip_left", "rubber_tip_right"}.issubset(start_contacts):
            raise RuntimeError(
                f"Cabinet handle grasp failed: {start_contacts}, grip center {self.body_pos('link_grasp_center')}, handle {self.data.geom(HANDLE).xpos}, base {base_pose(self)}"
            )
        # Follow the passive handle arc with the base and wrist. Motion() sets
        # only robot actuators. The measured hinge state is used for verification.
        tracked = []
        for angle in np.linspace(before, angle_goal, 170):
            self._track(pose(angle, 0.027), angle)
            tracked.append((self.door_angle(), self.handle_contacts()))
        for _ in range(30):
            self._track(pose(angle_goal, 0.027), angle_goal)
        final_contacts = self.handle_contacts()
        self.motion(0.4, gripper=0.035, left_wheel_vel=0, right_wheel_vel=0)
        for _ in range(32):
            self._track(pose(angle_goal, -0.09), angle_goal)
        self.motion(1.0, arm=0, left_wheel_vel=0, right_wheel_vel=0)
        self.motion(0.7)
        before_seat = self.door_angle()
        seating_contact = False
        if not opened and abs(before_seat) > 0.04:
            # The handle can snag a retreating finger. Seat the flat door face
            # with the closed fingertips after fully withdrawing from the bar.
            panel = FIXTURE + "_right_door_door"
            surface = self.data.geom(panel)
            local = self.model.geom(panel).id
            face = origin + rz(-before_seat) @ (surface.xpos - origin)
            self.motion(0.4, gripper=-0.015, wrist_yaw=0)
            for dy, n in [(-0.23, 80), (-0.045, 40), (0.026, 60)]:
                for _ in range(n):
                    self._track(face + [0, dy, 0], 0)
                    for contact in self.data.contact:
                        if local in contact.geom:
                            other = next(i for i in contact.geom if i != local)
                            name = self.model.body(self.model.geom_bodyid[other]).name
                            seating_contact |= "finger" in name or "tip" in name
            self.motion(1.0, arm=0, left_wheel_vel=0, right_wheel_vel=0)
            self.motion(0.5)
        result = self.verify_door(opened)
        if not result["verified"]:
            raise RuntimeError(f"Cabinet failed to settle: {result}, end contacts {final_contacts}")
        return {
            **result,
            "before_rad": before,
            "initial_contacts": sorted(start_contacts),
            "end_contacts": sorted(final_contacts),
            "contact_samples": sum(bool(c) for _, c in tracked),
            "arc_samples": len(tracked),
            "return_to_door_dock": navigation,
            "panel_seating_contact": seating_contact,
        }

    def verify_door(self, opened):
        angle = self.door_angle()
        speed = float(self.data.joint(JOINT).qvel[0])
        clear = True
        for contact in self.data.contact:
            names = [self.model.body(self.model.geom_bodyid[g]).name for g in contact.geom]
            if any(n.startswith(FIXTURE + "_right_door") for n in names) and any(
                "finger" in n or "tip" in n or "gripper" in n for n in names
            ):
                clear = False
                break
        return {
            "verified": bool(
                (angle > 1.15 if opened else abs(angle) < 0.05) and abs(speed) < 0.04 and clear
            ),
            "hinge_angle_rad": angle,
            "hinge_speed_rad_s": speed,
            "gripper_clear": clear,
        }
