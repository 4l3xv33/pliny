"""Contact-driven control of the instructor's articulated kitchen drawer."""

import argparse
import copy
from datetime import datetime
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from .assets import resolve_scene_assets
from .pipeline import run_request, write_json
from .physics import KitchenPhysics
from .planning import ground_command, transition


FIXTURE = "stack_3_main_group_2"
JOINT = FIXTURE + "_slidejoint"
HANDLE = FIXTURE + "_door_handle_handle"
DOCK = (2.95, -1.28, math.pi)
BOTH_PADS = {"rubber_tip_left", "rubber_tip_right"}


def _build_model(course_scene):
    # Start with the same mobile Stretch, countertop, jar and floor used in the
    # vision milestone. Replace the cabinet volume at the real drawer's site.
    root = ET.parse(course_scene.with_name("large_house_minimal.xml")).getroot()
    world = root.find("worldbody")
    counter = world.find("body[@name='kitchen_counter']")
    base = counter.find("geom[@name='counter_base']")
    counter.remove(base)
    original = ET.parse(course_scene).find(f".//body[@name='{FIXTURE}_main']")
    if original is None:
        raise ValueError(f"Course scene has no drawer named {FIXTURE}")
    # Retain all the source joint, frame, handle and inner-box collision geometry.
    # Full-scene decorative meshes reference the full RoboCasa asset library.
    for body in original.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
                body.remove(geom)
            else:
                geom.attrib.pop("material", None)
                geom.set("rgba", "0.52 0.43 0.34 1")
    world.append(original)
    # Preserve the solid counter base on either side of the replaced volume,
    # plus the shelving below it. Coordinates here are in the countertop frame.
    base_center = np.fromstring(base.get("pos"), sep=" ")
    half = np.fromstring(base.get("size"), sep=" ")
    origin = np.fromstring(counter.get("pos"), sep=" ")
    fixture_position = np.fromstring(original.get("pos"), sep=" ") - origin
    left = fixture_position[0] - 0.25
    right = fixture_position[0] + 0.25
    x0, x1 = base_center[0] - half[0], base_center[0] + half[0]
    z0, z1 = base_center[2] - half[2], base_center[2] + half[2]
    for name, a, b, h in [("left", x0, left, z1), ("right", right, x1, z1),
                           ("lower", left, right, fixture_position[2] - .105)]:
        piece = copy.deepcopy(base)
        piece.set("name", "counter_base_" + name)
        piece.set("pos", f"{(a+b)/2} {base_center[1]} {(z0+h)/2}")
        piece.set("size", f"{(b-a)/2} {half[1]} {(h-z0)/2}")
        counter.append(piece)
    resolve_scene_assets(root, course_scene)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class DrawerPhysics(KitchenPhysics):
    """Run at a known dock and use simulator geometry/joint feedback for this fixture."""

    def __init__(self, initial="closed"):
        if initial not in {"open", "closed"}:
            raise ValueError("The initial drawer state must be open or closed.")
        course = Path(os.environ.get("CS685_MATERIALS", Path.home() / "ament_ws/src/cs685_fall26_materials"))
        self.source = course / "casas/large_house/large_house.xml"
        self.model = _build_model(self.source)
        self.data = mujoco.MjData(self.model)
        index = self.model.jnt_qposadr[int(self.model.body("base_link").jntadr[0])]
        self.data.qpos[index:index+2] = DOCK[:2]
        self.data.qpos[index+3:index+7] = [math.cos(DOCK[2]/2), 0, 0, math.sin(DOCK[2]/2)]
        # A single dock has access to the drawer and the forward edge of the
        # countertop. Relocate the course jar once, at reset, then localize it
        # from camera images whenever a request involves the jar.
        jar_qpos = self.model.jnt_qposadr[int(self.model.body(self.jar_body).jntadr[0])]
        self.data.qpos[jar_qpos:jar_qpos+3] = [2.96, -.50, .948]
        self.held = False
        self.renderer = None
        self.held_marker_height = None
        self.current_item_station = None
        self.station = "kitchen-drawer"
        self.stations = {"kitchen-counter": (DOCK, (2.96, -.50, .92), "counter_top")}
        self.data.ctrl[:] = self.model.keyframe("home").ctrl
        self.motion(2, arm=0, lift=.8, wrist_yaw=0, wrist_roll=math.pi/2, wrist_pitch=0, gripper=.01)
        self.motion(1., head_pan=-math.pi/2, head_tilt=-.62)
        self.discovery = {"fixture_source": str(self.source), "fixture_body": FIXTURE + "_main",
                          "slide_joint": JOINT, "handle_geom": HANDLE, "initial_dock_xy_yaw": DOCK,
                          "jar_reset": "front of original countertop; camera required to localize jar",
                          "handle_pose_source": "known course fixture geometry and simulated joint state"}
        if initial == "open":
            self.discovery["initialization"] = self.operate(True)
        self.discovery["slide_position_m"] = self.slide_position()

    def motion(self, seconds, **targets):
        for actuator, value in targets.items():
            self.data.actuator(actuator).ctrl[0] = value
        mujoco.mj_step(self.model, self.data, nstep=round(seconds / self.model.opt.timestep))

    def slide_position(self):
        return float(self.data.joint(JOINT).qpos[0])

    def handle_contacts(self):
        handle_id = self.model.geom(HANDLE).id
        others = set()
        for contact in self.data.contact:
            a, b = contact.geom
            if handle_id in (a, b):
                other = b if a == handle_id else a
                others.add(self.model.body(self.model.geom_bodyid[other]).name)
        return others

    def _align(self, target):
        # The arm extends along world +Y at this dock. The original handle bar
        # spans X and a quarter turn of the wrist puts one finger above the bar.
        for _ in range(8):
            error = target - self.data.body("link_grasp_center").xpos
            arm = self.data.actuator("arm").length[0] + error[1]
            lift = self.data.joint("joint_lift").qpos[0] + error[2]
            self.motion(.5, arm=float(np.clip(arm, 0, .5)), lift=float(np.clip(lift, 0, 1.08)))

    def _verify_state(self, opened):
        pos = self.slide_position()
        velocity = float(self.data.joint(JOINT).qvel[0])
        contacts = self.handle_contacts()
        no_pad = not any("finger" in name or "tip" in name for name in contacts)
        reached = pos <= -.12 if opened else abs(pos) < .012
        return {"verified": bool(reached and no_pad and abs(velocity) < .02),
                "drawer_slide_m": pos, "drawer_speed_m_s": velocity, "gripper_clear": no_pad}

    def operate(self, opened):
        before = self.slide_position()
        handle = self.data.geom(HANDLE).xpos.copy()
        self.motion(.6, wrist_roll=math.pi/2, wrist_pitch=0., wrist_yaw=0., gripper=.01)
        self._align(handle + [0, -.10, 0])
        self._align(handle + [0, .02, 0])
        self.motion(1., gripper=-.02)
        contacts = self.handle_contacts()
        if not BOTH_PADS.issubset(contacts):
            raise RuntimeError(f"Handle grasp did not establish bilateral contact: {sorted(contacts)}")
        arm = float(self.data.actuator("arm").length[0])
        # Keep enough retraction reserve to withdraw after releasing an open drawer.
        end = max(.025, arm-.23) if opened else min(.50, arm + abs(before) + .035)
        for target in np.linspace(arm, end, 36):
            self.motion(.10, arm=float(target))
        ending_contacts = self.handle_contacts()
        if not BOTH_PADS.issubset(ending_contacts):
            raise RuntimeError(f"Handle grasp lost during motion: {sorted(ending_contacts)}")
        self.motion(.7, gripper=.01)
        self.motion(1.3, arm=0.)
        self.motion(.6)
        result = self._verify_state(opened)
        if not result["verified"]:
            raise RuntimeError(f"Drawer failed to settle after release: {result}")
        return {**result, "slide_before_m": before, "observed_handle_xyz_m": handle.tolist(),
                "initial_contacts": sorted(contacts), "end_of_stroke_contacts": sorted(ending_contacts)}

    def detect(self):
        from .perception import detect_mujoco_jar
        # Closing the offscreen render context after capture keeps the laptop's
        # memory available during the remaining physics steps.
        with mujoco.Renderer(self.model, height=480, width=640) as renderer:
            return detect_mujoco_jar(self.model, self.data, renderer)

    def infer_station(self, marker):
        from .perception import jar_support
        return jar_support(marker, {"kitchen-counter": ((2.70, -.645, .90), (3.20, -.33, .92))})

    def discover_jar(self):
        marker = self.detect()
        self.current_item_station = self.infer_station(marker)
        self.discovery["jar_observation"] = {"marker_id": 100, "xyz_m": marker.tolist(),
                                             "source": "Stretch head RGB-D camera",
                                             "support": self.current_item_station}

    def grip_contact(self):
        # The pads contact some grasped poses, the inner finger bodies others.
        names = [name for name, _ in self.contacts()]
        left = any("tip_left" in n or "finger_left" in n for n in names)
        right = any("tip_right" in n or "finger_right" in n for n in names)
        return bool(left and right and self.carried())

    def _inside(self):
        bottom = FIXTURE + "_inner_bottom"
        contacts = self.contacts()
        jar = self.body_pos(self.jar_body)
        low = self.data.site(FIXTURE + "_int_p0").xpos.copy()
        high = np.array([self.data.site(FIXTURE + suffix).xpos[i]
                         for i, suffix in enumerate(("_int_px", "_int_py", "_int_pz"))])
        inside = bool(np.all(low <= jar) and np.all(jar <= high))
        clear = not any("finger" in body or "tip" in body or "gripper" in body for body, _ in contacts)
        speed = float(np.linalg.norm(self.data.body(self.jar_body).cvel[3:]))
        has_bottom = any(geom == bottom for _, geom in contacts)
        return {"verified": bool(inside and has_bottom and clear and speed < .025),
                "jar_xyz_m": jar.tolist(), "inner_bounds_xyz_m": [low.tolist(), high.tolist()],
                "inner_bottom_contact": has_bottom, "support_geom": bottom if has_bottom else None,
                "gripper_clear": clear, "jar_speed_m_s": speed, "drawer_slide_m": self.slide_position()}

    def _place_in(self):
        if self.slide_position() > -.12 or not self.carried():
            raise RuntimeError("Placing requires an exposed drawer and a verified grasp.")
        bottom = self.data.geom(FIXTURE + "_inner_bottom").xpos.copy()
        front_y = float(self.data.site(FIXTURE + "_int_p0").xpos[1])
        counter = self.model.geom("counter_top")
        counter_front = self.data.geom("counter_top").xpos[1] - counter.size[1]
        # Select the middle of the exposed opening and release from just above
        # the countertop lip. Gravity carries the free jar onto the drawer floor.
        middle_y = (front_y + counter_front)/2
        # The fingertips rotate towards the base as this gripper opens. Bias
        # the approach towards the far side of the exposed opening so the jar
        # drops into the cavity without perching on the front-panel trim.
        release = np.array([bottom[0], middle_y + .025,
                            self.stations["kitchen-counter"][1][2] + self.held_marker_height - .05])
        arm, lift, yaw = self.arm_targets(release)
        self.motion(1.2, wrist_yaw=yaw)
        self.motion(1.7, arm=arm)
        self.motion(1., lift=lift)
        # Joint/gripper compliance permits a few cm of variation in the held
        # offset. Use simulator jar-pose feedback for final alignment at the lip.
        desired_y = middle_y + .013
        for _ in range(3):
            delta = desired_y - self.body_pos(self.jar_body)[1]
            if abs(delta) < .006:
                break
            correction = float(np.clip(delta, -.035, .035))
            self.motion(.6, arm=float(np.clip(self.data.actuator("arm").ctrl[0]+correction, 0, .5)))
        jar_before = self.body_pos(self.jar_body)
        names = [name for name, _ in self.contacts()]
        fingers = (any("tip_left" in n or "finger_left" in n for n in names)
                   and any("tip_right" in n or "finger_right" in n for n in names))
        if not fingers or abs(desired_y-jar_before[1]) > .025:
            raise RuntimeError(f"Jar lost alignment above drawer opening: {jar_before.tolist()}")
        for aperture in np.linspace(-.02, .035, 14):
            self.motion(.05, gripper=float(aperture))
        self.motion(.40)
        self.motion(1., lift=1.06)
        self.motion(1., arm=0.)
        self.motion(.6)
        result = self._inside()
        if not result["verified"]:
            raise RuntimeError(f"Jar did not settle inside the drawer: {result}")
        self.held, self.current_item_station = False, "kitchen-drawer"
        return {**result, "release_goal_xyz_m": release.tolist(), "jar_before_release_xyz_m": jar_before.tolist(),
                "release_alignment_source": "simulator jar pose and course drawer interior sites"}

    @property
    def world(self):
        items = ({"jam-jar": {"at": self.current_item_station, "aliases": ["jar", "jam"]}}
                 if self.held or self.current_item_station is not None else {})
        return {"robot_at": self.station, "rooms": {"kitchen": {"delivery_surface": "kitchen-counter"}},
                "items": items, "holding": "jam-jar" if self.held else None,
                "connections": [["kitchen-counter", "kitchen-drawer"]],
                "stations": {"kitchen-drawer": {"kind": "container", "room": "kitchen", "aliases": ["drawer"],
                                                "open": self.slide_position() <= -.12},
                             "kitchen-counter": {"kind": "surface", "room": "kitchen", "aliases": ["counter"]}},
                "fixture": self.discovery}

    def _at_dock(self):
        from .drive import base_pose
        pose = base_pose(self)
        at_dock = (math.dist(pose[:2], DOCK[:2]) < .045
                   and abs(math.remainder(pose[2]-DOCK[2], 2*math.pi)) < .08)
        return {"verified": at_dock, "measured_base_xy_yaw": list(pose), "target_dock": DOCK}

    def execute(self, action):
        transition(self.world, action)
        if action[0] == "move":
            # Both interaction targets share the same measured base docking pose.
            result = self._at_dock()
            if not result["verified"] or (self.held and not self.carried()):
                raise RuntimeError("Cannot switch targets: dock pose or carried jar changed.")
            self.station = action[2]
            return {**result, "shared_dock": True}
        if action == ("grab", "jam-jar", "kitchen-counter"):
            self.motion(1., arm=0., lift=1., wrist_roll=0., wrist_pitch=-.20, gripper=.04)
            return self.grasp()
        if action == ("place_in", "jam-jar", "kitchen-drawer"):
            return self._place_in()
        if action == ("open", "kitchen-drawer") or action == ("close", "kitchen-drawer"):
            return self.operate(action[0] == "open")
        raise ValueError(f"The drawer fixture cannot execute {action}.")

    def verify(self, goal):
        if goal[0] in {"is_open", "closed"} and goal[1] == "kitchen-drawer":
            return self._verify_state(goal[0] == "is_open")
        if tuple(goal) == ("item_in", "jam-jar", "kitchen-drawer"):
            return self._inside()
        if tuple(goal) == ("robot_carrying", "jam-jar"):
            return {"verified": self.grip_contact(), "contacts": sorted(self.contacts())}
        if goal[0] == "robot-at":
            return self._at_dock()
        if tuple(goal) == ("item_on", "jam-jar", "kitchen-counter"):
            return {"verified": ("kitchen_counter", "counter_top") in self.contacts(),
                    "contacts": sorted(self.contacts())}
        raise ValueError(f"The drawer fixture cannot verify {goal}.")


def run_drawer_request(command, out, initial="closed"):
    """Use the shared PDDL pipeline. The caller creates an empty output directory."""
    backend = DrawerPhysics(initial)
    # Determine whether the request needs vision before rendering. The execution
    # world contains the jar only after its marker is measured and grounded.
    vocabulary = backend.world
    vocabulary["items"] = {"jam-jar": {"at": "kitchen-counter", "aliases": ["jar", "jam"]}}
    predicate = ground_command(command, vocabulary)[0]
    if predicate in {"item_on", "item_in", "robot_carrying"}:
        backend.discover_jar()
    write_json(Path(out) / "discovery.json", backend.discovery)
    return run_request(command, backend.world, out, backend=backend, on_event=print)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command")
    parser.add_argument("--initial", choices=("closed", "open"), default="closed")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    try:
        out.mkdir(parents=True, exist_ok=False)
        report = run_drawer_request(args.command, out, initial=args.initial)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Drawer request failed: {error}\n")
    print(report["status"].upper(), out)


if __name__ == "__main__":
    main()
