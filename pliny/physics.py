"""Actuator-driven Stretch manipulation in the instructor's MuJoCo kitchen."""

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from .assets import resolve_scene_assets

# The renderer needs a headless context on a CPU-only ROS installation.
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np


def load_kitchen(scene_path):
    """Resolve assets against installed packages, without importing RoboCasa's GUI."""
    root = ET.parse(scene_path).getroot()
    from .house import add_house_geometry
    house = add_house_geometry(root, scene_path.with_name("large_house.xml"))
    resolve_scene_assets(root, scene_path)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), house


class KitchenPhysics:
    jar_body = "obj_main"
    camera_name = "d435i_camera_rgb"

    def __init__(self, scene_path=None, jar_offset=(0., 0.), jar_start="pickup-counter", on_event=None):
        course = Path(os.environ.get(
            "CS685_MATERIALS", Path.home() / "ament_ws/src/cs685_fall26_materials"
        ))
        self.scene_path = Path(scene_path or course / "casas/large_house/large_house_minimal.xml")
        self.on_event = on_event
        self.on_motion = None
        self.model, self.house = load_kitchen(self.scene_path)
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        from .mapping import StretchMapper
        self.mapper = StretchMapper(self.model)
        self.station = "pickup-counter"
        table_x, _, table_z = self.house.coffee_table
        north_edge = float(self.house.fixtures["apt_coffee_table"].high[1])
        nightstand = self.house.fixtures["apt_nightstand"]
        night_y = float(nightstand.center[1])
        night_edge = float(nightstand.low[0])
        self.stations = {
            # Each entry gives a base docking pose, a placement point and a support geom.
            "pickup-counter": ((3.0, -.87, math.pi), (3.01, -.315, .92), "counter_top"),
            "kitchen-counter": ((2.18, -.87, math.pi), (2.18, -.315, .92), "counter_top"),
            "coffee-table": ((table_x, north_edge+.56, 0.0),
                             (table_x, north_edge-.14, table_z), "house_apt_coffee_table"),
            "nightstand": ((night_edge-.55, night_y, math.pi/2),
                           (night_edge+.14, night_y, float(nightstand.high[2])), "house_apt_nightstand"),
        }
        # Test-fixture perturbation is applied only at reset, before settling and
        # observation. The grasp uses the rendered marker for every placement.
        offset = np.asarray(jar_offset, dtype=float)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("jar_offset must contain two finite meter offsets")
        jar_joint = int(self.model.body(self.jar_body).jntadr[0])
        jar_qpos = self.model.jnt_qposadr[jar_joint]
        if jar_start not in self.stations:
            raise ValueError(f"Unknown initial jar support: {jar_start}")
        if jar_start != "pickup-counter":
            x, y, z = self.stations[jar_start][1]
            self.data.qpos[jar_qpos:jar_qpos+3] = (x, y, z + .038)
        self.data.qpos[jar_qpos:jar_qpos+2] += offset
        self.data.ctrl[:] = self.model.keyframe("home").ctrl
        # Reproduce the starting configuration in the submitted Milestone V launch.
        base = self.model.body("base_link")
        idx = self.model.jnt_qposadr[int(base.jntadr[0])]
        self.data.qpos[idx:idx+2] = (3.0, -0.87)
        self.data.qpos[idx+3:idx+7] = (math.cos(3.14 / 2), 0, 0, math.sin(3.14 / 2))
        for name, value in (("lift", .88), ("head_pan", -math.pi/2), ("head_tilt", -.62)):
            self.data.joint("joint_" + name).qpos[0] = value
            self.data.actuator(name).ctrl[0] = value
        mujoco.mj_forward(self.model, self.data)
        self._carry_check = False
        self.motion(1.5, wrist_pitch=-.20)
        self.held_marker_height = None
        self.initial_observation = None
        self.discovery = []
        self.current_item_station = None
        self.held = False

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def save_views(self, output_dir, prefix):
        """Record an unannotated head image and an external view of the docking site."""
        import cv2
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        overview = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(overview)
        base = self.body_pos("base_link")
        target = self.stations[self.station][1]
        overview.lookat[:] = ((base[0]+target[0])/2, (base[1]+target[1])/2, .50)
        overview.distance = 2.5
        overview.azimuth = {"coffee-table": -65, "nightstand": 32}.get(self.station, 115)
        overview.elevation = -25
        files = {}
        view = mujoco.MjvOption()
        view.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.renderer.disable_depth_rendering()
        for name, camera in (("head", self.camera_name), ("overview", overview)):
            filename = f"{prefix}-{name}.png"
            self.renderer.update_scene(self.data, camera=camera, scene_option=view)
            bgr = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(Path(output_dir) / filename), bgr):
                raise OSError(f"Failed to write {filename}")
            files[name] = filename
        return files

    def motion(self, seconds, **targets):
        for name, pos in targets.items():
            self.data.actuator(name).ctrl[0] = pos
        # The Stretch XML has 360 native lidar rays. Actuators run at the
        # original physics timestep; sample rangefinders once each control
        # update rather than ray-casting hundreds of unused scans per second.
        old_flags = self.model.opt.disableflags
        self.model.opt.disableflags = old_flags | mujoco.mjtDisableBit.mjDSBL_SENSOR
        try:
            mujoco.mj_step(self.model, self.data, nstep=round(seconds / self.model.opt.timestep))
        finally:
            self.model.opt.disableflags = old_flags
        mujoco.mj_sensorPos(self.model, self.data)
        self.mapper.observe(self.data)
        if self.on_motion is not None:
            self.on_motion()

        if self._carry_check and not self.carried():
            item = getattr(self, "selected", "jam-jar").replace("-", " ")
            raise RuntimeError(f"Lost grip on the {item} at simulation time {self.data.time:.1f} s. "
                               f"position={self.body_pos(self.jar_body).tolist()}, contacts={self.contacts()}")

    def body_pos(self, name):
        return self.data.body(name).xpos.copy()

    def contacts(self):
        jar = self.model.body(self.jar_body).id
        results = set()
        for contact in self.data.contact:
            a, b = self.model.geom_bodyid[contact.geom]
            if jar in (a, b):
                index = 1 if a == jar else 0
                results.add((self.model.body((a,b)[index]).name,
                             self.model.geom(contact.geom[index]).name))
        return results

    def grip_contact(self):
        return {b for b, _ in self.contacts()} >= {"rubber_tip_left", "rubber_tip_right"}

    def carried(self):
        # Contacts migrate from the rubber tips onto the inner fingers as the
        # jar seats in the grasp. The free object must follow the wrist and be
        # supported only by the gripper throughout travel.
        contacts = self.contacts()
        gripper = (name for name, _ in contacts)
        distance = np.linalg.norm(self.body_pos(self.jar_body) - self.body_pos("link_grasp_center"))
        return bool(contacts and all("finger" in b or "tip" in b or "gripper" in b for b in gripper)
                    and distance < .115)

    def observe_marker(self):
        from .perception import detect_mujoco_jar
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        return detect_mujoco_jar(self.model, self.data, self.renderer, self.camera_name)

    def arm_targets(self, marker):
        base = self.data.body("base_link")
        rotation = base.xmat.reshape(3, 3).T
        point = rotation @ (marker - base.xpos)
        wrist = rotation @ (self.body_pos("link_wrist_yaw") - base.xpos)
        center = rotation @ (self.body_pos("link_grasp_center") - base.xpos)
        # JarPickup.grasp_targets from cs685_cv, in base coordinates.
        radius = math.hypot(*(center-wrist)[:2]) - .026
        across = (point[0] - wrist[0]) / radius
        if abs(across) >= 1:
            raise RuntimeError("Observed marker is outside the gripper's lateral reach")
        angle = math.asin(across)
        yaw = self.data.joint("joint_wrist_yaw").qpos[0] + angle - math.atan2(
            center[0] - wrist[0], wrist[1] - center[1])
        arm = self.data.actuator("arm").length[0] + wrist[1] - radius * math.cos(angle) - point[1]
        lift = self.data.joint("joint_lift").qpos[0] + point[2] - center[2] - .035
        return arm, lift, yaw

    def grasp(self):
        if abs(self.data.joint("joint_wrist_pitch").qpos[0] + .20) > .02:
            self.motion(1.6, wrist_pitch=-.20)
        marker = self.detect()
        source = self.infer_station(marker)
        if source != self.station:
            raise RuntimeError(f"Jar was observed at {source}, while the robot is at {self.station}")
        marker_height = float(marker[2] - self.stations[source][1][2])
        initial = self.body_pos(self.jar_body)
        arm, lift, yaw = self.arm_targets(marker)
        self.motion(1, gripper=.04)
        self.motion(2, lift=lift+.09, wrist_yaw=yaw)
        self.motion(2, arm=arm)
        self.motion(2, lift=lift)
        self.motion(.8, gripper=.0073)
        self.motion(1.2, gripper=-.02)
        self.motion(2.5, lift=min(lift+.18, 1.08))
        height_gain = self.body_pos(self.jar_body)[2]-initial[2]
        if not self.grip_contact() or height_gain < .055:
            raise RuntimeError(f"Grasp failed: lift {height_gain:.3f} m; contacts {self.contacts()}")
        self.held_marker_height = marker_height
        self.held = True
        self.current_item_station = None
        return {"marker_xyz_m": marker.tolist(), "lift_m": float(height_gain), "bilateral_contact": True}

    def detect(self):
        from .perception import observe_station_marker
        # The retracted gripper still occludes low tabletops at travel height.
        # Lower the empty arm at the inspection pose before sweeping the head.
        surface_z = self.stations[self.station][1][2]
        inspection_lift = float(np.clip(surface_z - .04, .60, .88))
        if not self.held and abs(self.data.joint("joint_lift").qpos[0] - inspection_lift) > .04:
            self.motion(1.8, arm=0., lift=inspection_lift)
        return observe_station_marker(self)

    def infer_station(self, marker):
        """Localize an observed marker within one of the semantic surface zones."""
        from .perception import jar_support
        supports = {}
        for name, (_, target, _) in self.stations.items():
            x, y, z = target
            supports[name] = ((x-.24, y-.11, z-.03), (x+.24, y+.11, z))
        return jar_support(marker, supports)

    @property
    def world(self):
        if self.initial_observation is None:
            self.discover()
        return {
            "robot_at": self.station,
            "holding": "jam-jar" if self.held else None,
            "rooms": {"kitchen": {"delivery_surface": "kitchen-counter"},
                      "living-room": {"delivery_surface": "coffee-table", "aliases": ["lounge"]},
                      "bedroom": {"delivery_surface": "nightstand"}},
            "stations": {
                "pickup-counter": {"kind": "surface", "room": "kitchen", "aliases": ["pickup area"]},
                "kitchen-counter": {"kind": "surface", "room": "kitchen", "aliases": ["counter"]},
                "coffee-table": {"kind": "surface", "room": "living-room", "aliases": ["table"]},
                "nightstand": {"kind": "surface", "room": "bedroom", "aliases": ["bedside table"]},
            },
            "items": {"jam-jar": {"at": self.current_item_station, "aliases": ["jar", "jam"]}},
            "connections": [[a, b] for i, a in enumerate(self.stations) for b in list(self.stations)[i+1:]],
        }

    def discover(self):
        """Search known inspection poses. The reset fixture never supplies an item location."""
        from .perception import AmbiguousMarker, MarkerNotVisible
        for station in dict.fromkeys([self.station, *self.stations]):
            event = {"inspection_station": station}
            self.discovery.append(event)
            if self.on_event:
                self.on_event(f"Searching for marker 100 at {station}")
            if self.station != station:
                event["navigation"] = self.navigate(self.station, station)
                self.station = station
            try:
                marker = self.detect()
                support = self.infer_station(marker)
            except AmbiguousMarker:
                raise
            except MarkerNotVisible as error:
                event.update(result="unresolved", reason=str(error))
                continue
            self.initial_observation, self.current_item_station = marker, support
            event.update(result="observed", item="jam-jar", support=support, xyz_m=marker.tolist())
            if self.on_event:
                self.on_event(f"Located the jam jar at {support}")
            return
        raise MarkerNotVisible("Could not localize the tagged jar at any known inspection station")

    def navigate(self, source, destination):
        from .drive import base_pose, follow_route
        self.close()  # Camera buffers are unnecessary while the base uses lidar and odometry.
        if self.held:
            # Pull the grasped object towards the chassis before entering tight aisles.
            self.motion(2, arm=.03)
            # Ease contact pressure after retracting. Sustained maximum closure
            # pushes the jar into the inner fingers and tilts it on long trips.
            self.motion(.7, gripper=-.006)
            height_difference = self.stations[destination][1][2] - self.stations[source][1][2]
            if height_difference > .01:
                # A grasp lifted from a coffee table can still travel below a kitchen
                # counter lip. Raise it in free space, ahead of the docking approach.
                lift = float(self.data.joint("joint_lift").qpos[0])
                self.motion(2, lift=min(1.08, lift + height_difference + .04))
            if not self.carried():
                raise RuntimeError("Object slipped while retracting for travel")
        else:
            self.motion(1.2, lift=1.0)
            self.motion(1.5, arm=0., wrist_yaw=0., wrist_pitch=-.20)
        pose = base_pose(self)
        end = self.stations[destination][0]
        self._carry_check = self.held
        try:
            counters = {"pickup-counter", "kitchen-counter"}
            if source in counters and destination in counters:
                # The verified approach path runs parallel to the counter. Reverse
                # wheel velocities when driving back along the same docking lane.
                if end[0] > pose[0]:
                    return self._reverse_counter_move(end)
                route = [pose[:2], end[:2]]
            else:
                # The pickup dock is intentionally inside the conservative A* margin.
                # A shallow, forward departure avoids turning against the counter.
                start_stage = (pose[0]-.84, -1.25) if source in counters else pose[:2]
                end_stage = (end[0]+.69, -1.25) if destination in counters else end[:2]
                route = [pose[:2], *self.house.route(start_stage, end_stage, clearance=.44)]
                if destination in counters:
                    route.append(end[:2])
            return follow_route(self, route, end[2])
        finally:
            self._carry_check = False

    def _reverse_counter_move(self, end):
        from .drive import base_pose
        start = base_pose(self)
        try:
            for _ in range(140):
                distance = end[0] - base_pose(self)[0]
                if distance < .015:
                    break
                speed = -min(5.5, max(2.4, distance * 50))
                self.motion(.15, left_wheel_vel=speed, right_wheel_vel=speed)
        finally:
            self.motion(.3, left_wheel_vel=0, right_wheel_vel=0)
        pose = base_pose(self)
        yaw_error = abs(math.remainder(pose[2] - end[2], 2 * math.pi))
        if math.dist(end[:2], pose[:2]) > .05 or yaw_error > .07:
            raise RuntimeError(f"Failed to reach reverse docking pose: {pose}")
        return {"wheel_distance_m": math.dist(start[:2], pose[:2]), "final_base_xy_yaw": list(pose)}

    def place(self, station):
        _, target, _ = self.stations[station]
        # The object-specific grasp height relative to a measured supporting
        # surface carries over to destinations at other heights.
        marker_height = self.held_marker_height
        marker_goal = np.array([target[0], target[1], target[2]+marker_height])
        arm, lift, yaw = self.arm_targets(marker_goal)
        self.motion(1.4, wrist_yaw=yaw)
        self.motion(2.0, arm=arm)
        self.motion(2.3, lift=lift)
        self.motion(1.2, gripper=.04)
        self.motion(1.6, lift=min(lift+.14,1.08))
        self.motion(1.6, arm=.03)
        self.motion(.8)
        result = self.check_support(station, precise=True)
        if not result["verified"]:
            raise RuntimeError(f"Released jar did not settle at requested station: {result}")
        self.held = False
        self.current_item_station = station
        self.held_marker_height = None
        return result

    def check_support(self, station, precise=False):
        _, target, surface = self.stations[station]
        position = self.body_pos(self.jar_body)
        contacts = self.contacts()
        distance = math.dist(position[:2], target[:2])
        support = any(geom == surface for _, geom in contacts)
        still = float(np.linalg.norm(self.data.body(self.jar_body).cvel[3:]))
        # Exclude the entire robot, including a palm or wrist touching the
        # object after its fingertips have opened.
        robot_root = self.model.body_rootid[self.model.body("base_link").id]
        gripper_clear = not any(self.model.body_rootid[self.model.body(body).id] == robot_root
                                for body, _ in contacts)
        # "On" is verified from object support, zone membership, and settling.
        # Report orientation separately so a tipped jar remains visible even if
        # the user requested only delivery to a surface.
        observed_station = None
        for name, (_, expected, support_name) in self.stations.items():
            dx, dy = np.abs(position[:2] - np.asarray(expected[:2]))
            if support_name == surface and dx < .24 and dy < .11:
                observed_station = name
                break
        up_z = self.data.body(self.jar_body).xmat.reshape(3, 3)[2, 2]
        tilt = math.degrees(math.acos(float(np.clip(up_z, -1, 1))))
        located = observed_station == station and (not precise or distance < .12)
        verified = bool(support and located and gripper_clear and still < .025)
        return {"verified": verified, "settled_xyz_m": position.tolist(),
                "horizontal_error_m": distance, "support_geom": surface if support else None,
                "speed_m_s": still, "gripper_clear": gripper_clear, "zone": observed_station,
                "tilt_deg": tilt, "upright": tilt < 15}

    def execute(self, action):
        from .planning import transition
        # Check preconditions before touching any actuator.
        transition(self.world, action)
        verb, *args = action
        if verb == "move":
            result = self.navigate(*args)
            self.station = args[1]
            return result
        if verb == "grab":
            return self.grasp()
        if verb == "place_on":
            return self.place(args[1])
        raise ValueError(f"Unsupported physical action: {action}")

    def verify(self, goal):
        from .drive import base_pose
        if goal[0] == "item_on":
            return self.check_support(goal[2])
        if goal[0] == "robot_carrying":
            return {"verified": bool(self.held and self.carried()),
                    "bilateral_tip_contact": self.grip_contact(),
                    "contact_bodies": sorted({b for b, _ in self.contacts()})}
        if goal[0] == "robot-at":
            pose = base_pose(self)
            target = self.stations[goal[1]][0]
            yaw_error = abs(math.remainder(pose[2]-target[2], 2 * math.pi))
            return {"verified": math.dist(pose[:2], target[:2]) < .05 and yaw_error < .07,
                    "final_base_xy_yaw": list(pose)}
        raise ValueError(f"Unsupported physical goal: {goal}")
