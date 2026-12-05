"""Publish the explorer's sensor-derived map and semantic evidence to ROS 2 / RViz."""

from array import array
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Path as RosPath
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .rooms import CUE_BY_LABEL

FRAME = "map"
# Keep room landmarks and the three task items legible in the 3D view. The full
# semantic-map.json still contains every observation and its original model label.
LANDMARKS = set(CUE_BY_LABEL) | {"chest of drawers", "dishwasher", "toilet", "bathtub"}
PALETTE = {
    "bedroom": (0.91, 0.54, 0.98),
    "kitchen": (1.0, 0.68, 0.15),
    "living room": (0.2, 0.85, 0.96),
    "hallway": (0.57, 0.92, 0.39),
    "unknown": (0.76, 0.76, 0.76),
}


def _header(stamp, frame=FRAME):
    return Header(stamp=stamp, frame_id=frame)


def _point(x, y, z):
    return Point(x=float(x), y=float(y), z=float(z))


def _marker(stamp, ns, ident, shape, color, xyz=(0.0, 0.0, 0.0)):
    marker = Marker(header=_header(stamp), ns=ns, id=int(ident), type=shape, action=Marker.ADD)
    marker.pose.position = _point(*xyz)
    marker.pose.orientation.w = 1.0
    marker.color.r, marker.color.g, marker.color.b = color
    marker.color.a = 1.0
    return marker


def _line(stamp, namespace, ident, path, color, z, width):
    m = _marker(stamp, namespace, ident, Marker.LINE_STRIP, color)
    m.scale.x = width
    m.points = [_point(xy[0], xy[1], z) for xy in path]
    return m


def _label(stamp, ns, ident, text, xyz, color, size):
    m = _marker(stamp, ns, ident, Marker.TEXT_VIEW_FACING, color, xyz)
    m.text, m.scale.z = text, size
    return m


def _pose(stamp, xytheta):
    p = PoseStamped(header=_header(stamp))
    p.pose.position = _point(xytheta[0], xytheta[1], 0.05)
    p.pose.orientation.z = math.sin(xytheta[2] * 0.5)
    p.pose.orientation.w = math.cos(xytheta[2] * 0.5)
    return p


def _base_tf(stamp, pose):
    transform = TransformStamped(header=_header(stamp), child_frame_id="base_link")
    transform.transform.translation.x = pose.pose.position.x
    transform.transform.translation.y = pose.pose.position.y
    transform.transform.rotation = pose.pose.orientation
    return transform


def _interesting(detection):
    return (
        detection["source"] == "household-yolov8n"
        or detection["label"].strip().lower() in LANDMARKS
    )


def occupancy_message(grid, origin, resolution, stamp):
    msg = OccupancyGrid(header=_header(stamp))
    msg.info.resolution = float(resolution)
    msg.info.width, msg.info.height = int(grid.shape[1]), int(grid.shape[0])
    msg.info.origin.position = _point(*origin[:2], 0)
    msg.info.origin.orientation.w = 1.0
    # In the controller row 0 is the bottom row. ROS uses the same convention.
    msg.data = array("b", np.ascontiguousarray(grid, dtype=np.int8).tobytes())
    return msg


def cloud_message(cloud, stamp):
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("rgb", "<u4"),
            ("class_id", "<u4"),
            ("confidence", "<f4"),
            ("supporting_views", "<u4"),
        ]
    )
    points = np.fromiter(
        (
            (x, y, z, (r << 16) | (g << 8) | b, cls, confidence, views)
            for x, y, z, r, g, b, cls, confidence, views in cloud.points()
        ),
        dtype=dtype,
        count=len(cloud.voxels),
    )
    fields = [
        PointField(
            name=name,
            offset=dtype.fields[name][1],
            datatype=(
                PointField.FLOAT32
                if name in ("x", "y", "z", "rgb", "confidence")
                else PointField.UINT32
            ),
            count=1,
        )
        for name in dtype.names
    ]
    # RGB8 in RViz accepts PCL's packed float32 representation for the rgb field.
    return PointCloud2(
        header=_header(stamp),
        height=1,
        width=len(points),
        fields=fields,
        is_bigendian=False,
        point_step=dtype.itemsize,
        row_step=points.nbytes,
        data=array("B", points.tobytes()),
        is_dense=True,
    )


class LiveRos:
    def __init__(self, out, node_name="pliny_explorer"):
        self.context = Context()
        rclpy.init(args=[], context=self.context)
        self.node = Node(node_name, context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.tf = TransformBroadcaster(self.node)
        retained = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        history = QoSProfile(
            depth=100,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.map_pub = self.node.create_publisher(OccupancyGrid, "/pliny/map", retained)
        self.cloud_pub = self.node.create_publisher(PointCloud2, "/pliny/cloud", retained)
        self.path_pub = self.node.create_publisher(RosPath, "/pliny/path", retained)
        self.nav_pub = self.node.create_publisher(MarkerArray, "/pliny/navigation", retained)
        self.rooms_pub = self.node.create_publisher(MarkerArray, "/pliny/rooms", retained)
        self.objects_pub = self.node.create_publisher(MarkerArray, "/pliny/objects", retained)
        self.image_pub = self.node.create_publisher(Image, "/pliny/camera/image", retained)
        self.events_pub = self.node.create_publisher(String, "/pliny/events", history)
        self.last_map = -math.inf
        self.last_motion = -math.inf
        self.last_goal_counts = (0, 0)
        self.last_goal_event = None
        self.marker_ids = {}
        self.detected = set()
        self.log = (Path(out) / "events.jsonl").open("a", encoding="utf-8", buffering=1) if out is not None else None

    def ok(self):
        return self.context.ok()

    def spin_once(self, timeout=0.0):
        if self.ok():
            self.executor.spin_once(timeout_sec=timeout)

    def event(self, message):
        line = str(message)
        when = datetime.now(timezone.utc)
        if self.log is not None:
            self.log.write(json.dumps({"time": when.isoformat(), "message": line}) + "\n")
        if self.ok():
            self.events_pub.publish(String(data=f"{when:%H:%M:%S} UTC   {line}"))
            self.node.get_logger().info(line)

    def close(self):
        if self.log is not None:
            self.log.close()
        self.executor.shutdown()
        self.node.destroy_node()
        if self.context.ok():
            self.context.shutdown()

    def _snapshot(self, pub, markers, stamp):
        ids = {(m.ns, m.id) for m in markers}
        removed = self.marker_ids.get(pub.topic_name, set()) - ids
        markers.extend(
            Marker(header=_header(stamp), ns=ns, id=i, action=Marker.DELETE)
            for ns, i in sorted(removed)
        )
        self.marker_ids[pub.topic_name] = ids
        pub.publish(MarkerArray(markers=markers))

    def navigation(self, controller, path, force=False):
        if not self.ok():
            return
        self.spin_once()
        now = monotonic()
        # Send large grids at 2 Hz, and lightweight pose/goal updates at 10 Hz.
        if not force and now - self.last_motion < 0.1:
            return
        self.last_motion = now
        stamp = self.node.get_clock().now().to_msg()
        pose = _pose(stamp, controller.pose)
        self.tf.sendTransform(_base_tf(stamp, pose))
        arrow = _marker(stamp, "Stretch", 0, Marker.ARROW, (0.20, 1.0, 0.33))
        arrow.pose = pose.pose
        arrow.pose.position.z = 0.14
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.65, 0.24, 0.22
        markers = [arrow]
        route = controller._route
        counts = (controller.goals, controller.viewpoint_goals)
        if route and not controller.done:
            goal = route[-1]
            markers.append(
                _line(
                    stamp,
                    "planned route",
                    0,
                    [controller.pose, *route],
                    (1.0, 0.76, 0.12),
                    0.08,
                    0.055,
                )
            )
            end = _marker(
                stamp,
                "navigation target",
                0,
                Marker.SPHERE,
                (1.0, 0.59, 0.10),
                (goal[0], goal[1], 0.13),
            )
            end.scale.x, end.scale.y, end.scale.z = 0.24, 0.24, 0.24
            markers.append(end)
            if counts != self.last_goal_counts:
                kind = (
                    "inspection viewpoint" if counts[1] > self.last_goal_counts[1] else "frontier"
                )
                previous = self.last_goal_event
                # The controller sometimes reselects a nearby cell on the same
                # frontier. Keep the goal marker precise without flooding the panel.
                if (
                    previous is None
                    or kind != previous[0]
                    or (now - previous[2] >= 12.0 and math.dist(goal, previous[1]) >= 0.75)
                ):
                    self.event(f"Navigating to {kind} at ({goal[0]:.1f}, {goal[1]:.1f}) m.")
                    self.last_goal_event = (kind, tuple(goal), now)
        self.last_goal_counts = counts
        self._snapshot(self.nav_pub, markers, stamp)
        if force or now - self.last_map >= 0.5:
            self.last_map = now
            self.map_pub.publish(
                occupancy_message(controller.grid, controller.origin, controller.resolution, stamp)
            )
            self.path_pub.publish(
                RosPath(header=_header(stamp), poses=[_pose(stamp, p) for p in path])
            )

    def rooms(self, snapshot):
        for message in snapshot["events"]:
            self.event(message)
        if not self.ok():
            return
        markers = []
        stamp = self.node.get_clock().now().to_msg()
        for room in snapshot["rooms"]:
            ident, name, xy = room["id"], room["label"], room["center_xy"]
            color = PALETTE.get(name.replace("-", " "), PALETTE["unknown"])
            outline = room["outline_xy"]
            if len(outline) >= 3:
                markers.append(
                    _line(
                        stamp, "room boundaries", ident, [*outline, outline[0]], color, 0.14, 0.095
                    )
                )
            markers.append(
                _label(
                    stamp,
                    "room names",
                    ident,
                    f"Region {ident}: {name}",
                    (xy[0], xy[1], 2.50),
                    color,
                    0.52,
                )
            )
        self._snapshot(self.rooms_pub, markers, stamp)

    def _surfaces_and_objects(self, perception, stamp):
        self.cloud_pub.publish(cloud_message(perception.cloud, stamp))
        markers = []
        for i, track in enumerate(perception.memory.tracks):
            if not _interesting(track):
                continue
            x, y, z = track["position_m"]
            target = track["source"] == "household-yolov8n"
            # Single-view landmark hypotheses are in the event log. Wait for
            # corroboration before covering the cloud with those labels.
            if not target and len(track["views"]) < 2:
                continue
            color = (0.22, 1.0, 0.8) if target else (0.98, 0.94, 0.66)
            dot = _marker(stamp, "detected objects", i, Marker.SPHERE, color, (x, y, z))
            dot.scale.x, dot.scale.y, dot.scale.z = 0.10, 0.10, 0.10
            markers.extend(
                (
                    dot,
                    _label(
                        stamp,
                        "object labels",
                        i,
                        track["label"].replace("_", " "),
                        (x, y, z + 0.14),
                        color,
                        0.16,
                    ),
                )
            )
        self._snapshot(self.objects_pub, markers, stamp)

    def prior(self, perception):
        if self.ok():
            self._surfaces_and_objects(perception, self.node.get_clock().now().to_msg())

    def observation(self, view, rgb, perception):
        if not self.ok():
            return
        stamp = self.node.get_clock().now().to_msg()
        observations = perception.frames[-1]["predictions"]
        for obs in observations:
            if not _interesting(obs) or "position_m" not in obs:
                continue
            key = (obs["source"], obs["label"])
            if key in self.detected:
                continue
            self.detected.add(key)
            x, y, z = obs["position_m"]
            self.event(
                f"Detected {obs['label'].replace('_', ' ')} in {view['name']} "
                f"({obs['source']}, confidence {obs['confidence']:.2f}) "
                f"at map ({x:.1f}, {y:.1f}, {z:.1f}) m."
            )
        self._surfaces_and_objects(perception, stamp)
        # Calibration is published for the exposure that produced this image.
        camera = TransformStamped(
            header=_header(stamp, "base_link"), child_frame_id="pliny_camera_optical"
        )
        base = np.asarray(view["base_from_optical"])
        (
            camera.transform.translation.x,
            camera.transform.translation.y,
            camera.transform.translation.z,
        ) = map(float, base[:3, 3])
        q = Rotation.from_matrix(base[:3, :3]).as_quat()
        (
            camera.transform.rotation.x,
            camera.transform.rotation.y,
            camera.transform.rotation.z,
            camera.transform.rotation.w,
        ) = map(float, q)
        # The head sweep can brake the moving base between navigation ticks.
        # Publish both transforms at the image stamp using its measured base pose.
        self.tf.sendTransform([_base_tf(stamp, _pose(stamp, view["pose"])), camera])
        h, w = rgb.shape[:2]
        scale = min(1.0, 640.0 / max(h, w))
        im = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        for obs in observations:
            if obs["source"] != "household-yolov8n" or "bbox_xyxy" not in obs:
                continue
            x0, y0, x1, y1 = np.rint(np.asarray(obs["bbox_xyxy"]) * scale).astype(int)
            cv2.rectangle(im, (x0, y0), (x1, y1), (70, 255, 170), 1)
            cv2.putText(
                im,
                obs["label"].replace("_", " "),
                (x0, max(11, y0 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (70, 255, 170),
                1,
                cv2.LINE_AA,
            )
        self.image_pub.publish(
            Image(
                header=_header(stamp, camera.child_frame_id),
                height=im.shape[0],
                width=im.shape[1],
                encoding="rgb8",
                step=im.shape[1] * 3,
                data=array("B", im.tobytes()),
            )
        )
