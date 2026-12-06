"""Actuator-driven tasks in the intact instructor large_house.xml scene."""
from itertools import combinations
import math
import json
from pathlib import Path

import mujoco
import numpy as np

from .physics import KitchenPhysics
from .course_scene import course_xml, load_course_scene
from .drive import base_pose, follow_route
from .house import FLOORS, HouseMap, _fixtures
from .mapping import StretchMapper
from .planning import transition


class CoursePhysics(KitchenPhysics):
    """Reuse Stretch's closed-loop actuators, localizing targets in the known simulator."""
    objects = {"jam-jar": "obj_main", "water-bottle": "distr_counter_main",
               "milk-container": "distr_cab_main"}

    aliases = {"jam-jar": ["jar", "jam"], "water-bottle": ["bottle", "bottle of water"],
               "milk-container": ["milk", "milk carton"]}

    def __init__(self, *, resume_exploration=None, course_map=None):
        self.model, self.data = load_course_scene()
        self.scene_path = course_xml()
        fixtures = _fixtures(self.scene_path)
        missing = FLOORS - {fixture.name for fixture in fixtures}
        missing.update(name for name in self.objects.values()
                       if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) < 0)
        if missing:
            raise ValueError(f"Physical delivery in {self.scene_path} requires the course stations and objects. "
                             f"Missing: {', '.join(sorted(missing))}. This scene can still be explored.")
        self.house = HouseMap(fixtures)
        self.renderer = self.on_motion = self.on_event = None
        self.mapper = StretchMapper(self.model)
        self.held = self._carry_check = False
        self.held_marker_height = None
        self.selected = "jam-jar"
        self.jar_body = self.objects[self.selected]
        self.map_origin_world = (3.04, -3., math.pi / 2)
        self.survey_map_pose = None
        self.survey_path = []
        self.survey_world_trace = None
        if resume_exploration is None:
            self.motion(.65)
        else:
            from .course_handoff import resume_course_state
            folder = Path(resume_exploration)
            self.survey_map_pose, self.survey_world_trace = resume_course_state(folder, self.model, self.data)
            self.survey_path = json.loads((folder / "trajectory.json").read_text())
        if course_map is not None:
            from .course_route_map import apply_course_map, course_map_origin
            self.map_origin_world = course_map_origin(course_map)
            apply_course_map(self.house, course_map)
        # Positions and support heights of the graspable objects are read after settling.
        self.stations = {
            "kitchen-waypoint": ((3.04, -3., math.pi / 2), (3.04, -3., 0), None),
            "pickup-counter": ((3.01, -.96, math.pi), (3.01, -.30, .92), "counter_main_main_group_top_4"),
            "kitchen-counter": ((2.05, -.96, math.pi), (2.05, -.30, .92), "counter_main_main_group_top_2"),
            "milk-counter": ((2.64, -.94, math.pi), (2.64, -.135, .92), "counter_main_main_group_top_3"),
            "sink": ((1.10, -1.98, -math.pi / 2), (.305, -1.98, .748), "sink_left_group_bottom"),
            "coffee-table": ((3.79, -13.06, 0), (3.79, -13.76, .64), "apt_coffee_table_collision"),
            "nightstand": ((6.54, -7.31, math.pi / 2), (7.23, -7.31, .70), "apt_nightstand"),
        }
        self.station = "kitchen-waypoint"
        self.survey_room = None
        if resume_exploration is not None:
            self.station = "survey-waypoint"
            x, y, yaw = base_pose(self)
            self.stations[self.station] = ((x, y, yaw), (x, y, 0.), None)
            floors = {"kitchen": "floor_room_main", "hallway": "apt_hall_floor",
                      "living-room": "apt_living_floor", "bedroom": "apt_bedroom_floor"}
            # The nearest floor box also handles a pose centered at a doorway seam.
            def floor_distance(room):
                box = self.house.fixtures[floors[room]]
                nearest = np.clip((x, y), box.low[:2], box.high[:2])
                return math.dist((x, y), nearest)
            self.survey_room = min(floors, key=floor_distance)
        self.locations = {}
        for item, body in self.objects.items():
            self.jar_body = body
            supported = {geom for _, geom in self.contacts()}
            xy = self.body_pos(body)[:2]
            found = [s for s, (_, target, geom) in self.stations.items()
                     if geom in supported and math.dist(xy, target[:2]) < .24]
            if len(found) != 1:
                raise RuntimeError(f"Could not localize {item} on its course fixture: {supported}, {xy}")
            self.locations[item] = found[0]
        self.jar_body = self.objects[self.selected]

    @property
    def world(self):
        stations = {}
        for station in self.stations:
            room = {"coffee-table": "living-room", "nightstand": "bedroom"}.get(station, "kitchen")
            stations[station] = {"kind": "surface", "room": room}
        stations["kitchen-waypoint"]["kind"] = "waypoint"
        stations["sink"].update(kind="container", open=True, always_open=True)
        held = self.selected if self.held else None
        rooms = {"kitchen": {"delivery_surface": "kitchen-counter"},
                 "living-room": {"delivery_surface": "coffee-table", "aliases": ["lounge"]},
                 "bedroom": {"delivery_surface": "nightstand"}}
        if self.survey_room:
            stations["survey-waypoint"] = {"kind": "waypoint", "room": self.survey_room}
            rooms.setdefault(self.survey_room, {})
        return {"robot_at": self.station, "holding": held,
                "rooms": rooms,
                "stations": stations,
                "items": {item: {"at": location, "aliases": self.aliases[item]}
                          for item, location in self.locations.items()},
                "connections": list(combinations(self.stations, 2))}

    def carried(self):
        if super().carried():
            return True
        if self.selected != "water-bottle":
            return False
        # The inner fingers can support the bottleneck with the bottle's
        # center farther below the fingertips than the shorter jar's center.
        fingers = {name for name, _ in self.contacts()}
        left = {"link_gripper_finger_left", "rubber_tip_left"}
        right = {"link_gripper_finger_right", "rubber_tip_right"}
        distance = math.dist(self.body_pos(self.jar_body), self.body_pos("link_grasp_center"))
        return bool(fingers & left and fingers & right and fingers <= left | right and distance < .16)

    def grip_contact(self):
        if self.selected != "milk-container":
            return super().grip_contact()
        # The wider carton seats on the inner finger pads before the tips meet.
        fingers = {name for name, _ in self.contacts()}
        return (bool(fingers & {"rubber_tip_left", "link_gripper_finger_left"})
                and bool(fingers & {"rubber_tip_right", "link_gripper_finger_right"})
                and self.carried())

    def detect(self):
        # Known-scene pose sensor. Supply the point above the grip center expected
        # by the existing IK, independent of ArUco visibility and object texture.
        point = self.body_pos(self.jar_body)
        point[2] += {"jam-jar": .028, "water-bottle": .050, "milk-container": .04}[self.selected]
        return point

    def infer_station(self, marker):
        return self.locations[self.selected]

    def navigate(self, source, destination):
        if self.held:
            self.motion(2, arm=.03)
            if self.selected != "water-bottle":
                self.motion(.7, gripper=-.006)
            dz = self.stations[destination][1][2] - self.stations[source][1][2]
            if dz > 0:
                self.motion(2, lift=min(1.08, float(self.data.joint("joint_lift").qpos[0]) + dz + .04))
        else:
            self.motion(1.2, lift=1.0)
            self.motion(1.5, arm=0., wrist_yaw=0., wrist_pitch=-.20)
        pose = base_pose(self)
        end = self.stations[destination][0]
        # Docking is the final approach outside the conservative transit margin.
        stages = {"pickup-counter":(3.7, -1.35), "kitchen-counter":(2.87, -1.35),
                  "milk-counter":(3.33, -1.35), "sink":(1.35, -1.98)}
        depart = stages.get(source, pose[:2])
        arrive = stages.get(destination, end[:2])
        route = [pose[:2]]
        if source == "survey-waypoint":
            # The explorer can stop closer to obstacles than the task planner's
            # padded transit grid allows. Retrace measured wheel travel up to
            # the first point with enough clearance to begin the normal route.
            for visited in reversed(self.survey_world_trace):
                cell = np.rint((np.asarray(depart) - self.house.origin) / self.house.resolution).astype(int)
                if (all(0 <= i < n for i, n in zip(cell, self.house.clearance.shape))
                        and self.house.clearance[tuple(cell)] > .40 + self.house.resolution / 2):
                    break
                depart = tuple(visited[:2])
                if math.dist(route[-1], depart) >= .05:
                    route.append(depart)
        route.extend(self.house.route(depart, arrive, clearance=.40))
        if arrive != end[:2]:
            route.append(end[:2])
        self._carry_check = self.held
        try:
            return follow_route(self, route, end[2])
        finally:
            self._carry_check = False

    def execute(self, action):
        transition(self.world, action)
        op, *args = action
        if op == "move":
            result = self.navigate(*args)
            self.station = args[1]
            return result
        if op == "grab":
            self.selected = args[0]
            self.jar_body = self.objects[self.selected]
            if self.selected == "water-bottle":
                from .course_bottle import grasp_bottle
                result = grasp_bottle(self)
            else:
                result = self.grasp()
                result["known_scene_grasp_reference_xyz_m"] = result.pop("marker_xyz_m")
            self.locations[self.selected] = None
            return result
        if op in ("place_on", "place_in"):
            if self.selected == "water-bottle":
                from .course_bottle import place_bottle
                result = place_bottle(self, args[1])
            else:
                result = self.place(args[1])
            self.locations[self.selected] = args[1]
            return result
        raise ValueError(f"Unsupported physical action {op}")

    def verify(self, goal):
        if goal[0] in ("item_on", "item_in"):
            item, station = goal[1:]
            previous = self.jar_body
            self.jar_body = self.objects[item]
            try:
                return self.check_support(station)
            finally:
                self.jar_body = previous
        return super().verify(goal)
