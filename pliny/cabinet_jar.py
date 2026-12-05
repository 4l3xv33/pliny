"""Contact-verified jam-jar transfer at the course hinged cabinet station."""

from pathlib import Path
import math

import numpy as np

from .drive import base_pose, follow_route
from .cabinet import CabinetPhysics, FIXTURE, SHELF, COUNTER_JAR, SHELF_JAR
from .pipeline import run_request, write_json
from .planning import transition

CABINET = "kitchen-cabinet"
COUNTER = "kitchen-counter"


JAR_DOCK = (3.32, -1.22)


class CabinetStation(CabinetPhysics):
    def jar_bounds(self):
        """Bounds of the jar's collision meshes, in world coordinates."""
        jar = self.model.body(self.jar_body)
        clouds = []
        for gid in range(jar.geomadr[0], jar.geomadr[0] + jar.geomnum[0]):
            if not (self.model.geom_contype[gid] or self.model.geom_conaffinity[gid]):
                continue
            mesh = self.model.geom_dataid[gid]
            start = self.model.mesh_vertadr[mesh]
            points = self.model.mesh_vert[start : start + self.model.mesh_vertnum[mesh]]
            clouds.append(
                points @ self.data.geom_xmat[gid].reshape(3, 3).T + self.data.geom_xpos[gid]
            )
        cloud = np.concatenate(clouds)
        return cloud.min(axis=0), cloud.max(axis=0)

    def jar_support(self, station):
        low, high = self.jar_bounds()
        shelf = self.data.geom(SHELF).xpos
        half = self.model.geom(SHELF).size
        if station == CABINET:
            top = (
                self.data.geom(FIXTURE + "_top").xpos[2] - self.model.geom(FIXTURE + "_top").size[2]
            )
            z = shelf[2] + half[2]
            # Entire collision hull fits between the shelf edges and under the top.
            inside = np.all(low[:2] >= shelf[:2] - half[:2]) and np.all(
                high[:2] <= shelf[:2] + half[:2]
            )
            inside = bool(inside and low[2] >= z - 0.004 and high[2] < top)
            support = SHELF
        else:
            inside = np.linalg.norm(self.body_pos(self.jar_body)[:2] - COUNTER_JAR[:2]) < 0.12
            support = "counter_top"
        contacts = self.contacts()
        supported = any(geom == support for body, geom in contacts)
        robot_root = self.model.body_rootid[self.model.body("base_link").id]
        clear = not any(
            self.model.body_rootid[self.model.body(b).id] == robot_root for b, _ in contacts
        )
        velocity = self.data.body(self.jar_body).cvel
        speed, angular_speed = float(np.linalg.norm(velocity[3:])), float(
            np.linalg.norm(velocity[:3])
        )
        return dict(
            verified=bool(inside and supported and clear and speed < 0.015 and angular_speed < 0.2),
            support_geom=support if supported else None,
            inside_target=bool(inside),
            jar_xyz_m=self.body_pos(self.jar_body).tolist(),
            jar_bounds_xyz_m=[low.tolist(), high.tolist()],
            gripper_clear=clear,
            speed_m_s=speed,
            angular_speed_rad_s=angular_speed,
        )

    def bilateral(self):
        names = [name for name, geom in self.contacts() if "tip" in name or "finger" in name]
        return any("left" in name for name in names) and any("right" in name for name in names)

    def require_grasp(self):
        if not (self.bilateral() and self.carried()):
            raise RuntimeError(f"Lost bilateral jar grasp: {self.contacts()}")

    def at_jar_dock(self):
        x, y, yaw = base_pose(self)
        return (
            math.dist((x, y), JAR_DOCK) < 0.05
            and abs(math.remainder(math.pi - yaw, 2 * math.pi)) < 0.07
        )

    def drive_to_jar_dock(self):
        if self.at_jar_dock():
            return {"final_base_xy_yaw": list(base_pose(self)), "already_docked": True}
        # Retract and raise the arm above the door during the drive round its edge.
        self.motion(1.5, arm=0, lift=0.85, wrist_roll=0, wrist_yaw=1.45, wrist_pitch=-0.6)
        approach = (JAR_DOCK[0], base_pose(self)[1])
        return follow_route(self, [approach, JAR_DOCK], math.pi)

    def check_access(self, station):
        if station == CABINET and self.door_angle() <= 1.15:
            raise RuntimeError("Open the cabinet before passing its front plane")

    def pick_jar(self, station):
        self.check_access(station)
        initial = self.jar_support(station)
        if not initial["verified"]:
            raise RuntimeError(f"Jar is not resting on {station}: {initial}")
        self.motion(1.2, arm=0, wrist_yaw=0, wrist_roll=0, wrist_pitch=-0.20, gripper=0.04)
        # The dedicated fixture supplies the lid pose for this manipulation test.
        marker = self.data.geom("jam_aruco_backing").xpos.copy()
        arm, lift, yaw = self.arm_targets(marker)
        self.motion(1.5, lift=lift + 0.055, wrist_yaw=yaw)
        self.motion(1.8, arm=arm)
        self.motion(1.3, lift=lift)
        self.motion(0.8, gripper=0.0073)
        self.motion(1.0, gripper=-0.02)
        self.motion(1.5, lift=min(lift + 0.09, 1.08))
        self.require_grasp()
        gain = self.body_pos(self.jar_body)[2] - initial["jar_xyz_m"][2]
        if gain < 0.045:
            raise RuntimeError(f"Insufficient lift from {station}: {gain:.3f} m")
        self.motion(1.8, arm=0)
        self.require_grasp()
        front = self.data.site(FIXTURE + "_ext_p0").xpos[1]
        clearance = float(front - self.jar_bounds()[1][1])
        if station == CABINET and clearance < 0.015:
            raise RuntimeError(f"Jar did not clear cabinet opening: {clearance:.3f} m")
        self.held = True
        self.current_item_station = None
        return dict(
            verified=True,
            initial_support=initial,
            lift_m=float(gain),
            bilateral_contact=True,
            jar_xyz_m=self.body_pos(self.jar_body).tolist(),
            clearance_in_front_of_cabinet_m=clearance,
            grasp_target_source="simulated lid pose and robot joint feedback",
        )

    def deposit_jar(self, station):
        self.check_access(station)
        self.require_grasp()
        xy = np.array(SHELF_JAR[:2] if station == CABINET else COUNTER_JAR[:2])
        support = SHELF if station == CABINET else "counter_top"
        top = self.data.geom(support).xpos[2] + self.model.geom(support).size[2]
        # Translate the held object at retracted extension to the destination
        # height before passing horizontally through the cabinet opening.
        bottom = self.jar_bounds()[0][2]
        lift = self.data.joint("joint_lift").qpos[0] + top + 0.045 - bottom
        self.motion(1.8, lift=float(lift))
        self.require_grasp()
        arm = self.data.actuator("arm").length[0] + xy[1] - self.body_pos(self.jar_body)[1]
        if not -0.01 < arm < 0.51:
            raise RuntimeError(f"Placement outside arm workspace: {arm:.3f} m")
        self.motion(1.9, arm=float(np.clip(arm, 0, 0.50)))
        self.require_grasp()
        bottom = self.jar_bounds()[0][2]
        lift = self.data.joint("joint_lift").qpos[0] + top + 0.004 - bottom
        self.motion(1.4, lift=float(lift))
        before = self.body_pos(self.jar_body).tolist()
        if station == CABINET:
            low, high = self.jar_bounds()
            center = self.data.geom(SHELF).xpos[:2]
            half = self.model.geom(SHELF).size[:2]
            if np.any(low[:2] < center - half) or np.any(high[:2] > center + half):
                raise RuntimeError("Held jar is outside the shelf footprint; cannot release")
        if np.linalg.norm(np.asarray(before[:2]) - xy) > 0.08:
            raise RuntimeError("Held jar is too far from the selected placement point")
        for aperture in np.linspace(-0.02, 0.04, 12):
            self.motion(0.065, gripper=float(aperture))
        self.motion(0.5)
        self.motion(1.0, lift=float(lift + 0.065))
        self.motion(1.2, arm=0)
        self.motion(0.6)
        result = self.jar_support(station)
        if not result["verified"]:
            raise RuntimeError(f"Jar did not settle on {station}: {result}")
        self.held, self.current_item_station = False, station
        return dict(**result, jar_before_release_xyz_m=before)

    @property
    def world(self):
        return dict(
            robot_at=self.station,
            rooms={"kitchen": {"delivery_surface": COUNTER}},
            items={"jam-jar": {"at": self.current_item_station, "aliases": ["jar", "jam"]}},
            holding="jam-jar" if self.held else None,
            connections=[[CABINET, COUNTER]],
            stations={
                COUNTER: {"kind": "surface", "room": "kitchen", "aliases": ["counter"]},
                CABINET: {
                    "kind": "container",
                    "room": "kitchen",
                    "aliases": ["cabinet", "cabinet door", "kitchen cabinet door"],
                    "open": self.door_angle() > 1.15,
                },
            },
        )

    def execute(self, action):
        transition(self.world, action)
        verb = action[0]
        if verb in ("open", "close"):
            return self.operate(verb == "open")
        if verb == "move":
            # Both jar operations use the same arm dock in front of this shelf.
            if self.held and not self.at_jar_dock():
                raise RuntimeError("Loaded arm left the shared jar dock")
            navigation = self.drive_to_jar_dock()
            self.station = action[2]
            return dict(
                verified=self.at_jar_dock(), station=self.station, jar_dock_navigation=navigation
            )
        if verb == "grab":
            navigation = self.drive_to_jar_dock()
            return {**self.pick_jar(action[2]), "jar_dock_navigation": navigation}
        if verb in ("place_in", "place_on"):
            return self.deposit_jar(action[2])
        raise ValueError(f"Unsupported cabinet action: {action}")

    def verify(self, goal):
        if goal[0] in ("closed", "is_open"):
            return self.verify_door(goal[0] == "is_open")
        if goal[0] == "robot_carrying":
            return dict(
                verified=bool(self.held and self.bilateral() and self.carried()),
                bilateral_contact=self.bilateral(),
                jar_xyz_m=self.body_pos(self.jar_body).tolist(),
            )
        if goal[0] in ("item_on", "item_in"):
            return self.jar_support(goal[2])
        if goal[0] == "robot-at":
            return dict(verified=self.station == goal[1], base_pose=list(base_pose(self)))
        raise ValueError(f"Unsupported cabinet goal: {goal}")


def run_cabinet_request(command, out, *, initial="closed", jar_start="counter", runner=run_request):
    station = CabinetStation(initial=initial, jar_start=jar_start)
    try:
        station.discovery["initial_jar_support"] = station.jar_support(station.current_item_station)
        write_json(Path(out) / "discovery.json", station.discovery)
        return runner(command, station.world, out, backend=station, on_event=print)
    finally:
        station.close()
