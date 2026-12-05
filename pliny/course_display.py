"""Publish Stretch and the three stock objects in the surveyed course map frame."""

import math
from time import monotonic

import mujoco
import numpy as np
from geometry_msgs.msg import TransformStamped
from scipy.spatial.transform import Rotation
from nav_msgs.msg import Path
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .live_ros import _base_tf, _header, _label, _marker, _pose

STOCK_BODIES = {"jam jar": "obj_main", "water bottle": "distr_counter_main",
                "milk container": "distr_cab_main"}


def map_frame(world_pose, map_pose):
    """Rigid transform taking the world-frame anchor into its surveyed map pose."""
    yaw = map_pose[2] - world_pose[2]
    rot = Rotation.from_euler("z", yaw).as_matrix()
    shift = np.array([*map_pose[:2], 0.]) - rot @ np.array([*world_pose[:2], 0.])
    return rot, shift, yaw


class CourseDisplay:
    def __init__(self, node, backend):
        self.node, self.backend = node, backend
        retained = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.nav = node.create_publisher(MarkerArray, "/pliny/navigation", retained)
        self.path_pub = node.create_publisher(Path, "/pliny/path", retained)
        self.camera_pub = node.create_publisher(Image, "/pliny/camera/image", 1)
        self.tf = TransformBroadcaster(node)
        # New saved-map sessions begin at the known course spawn. After live
        # exploration, continue publishing exactly the explorer's final map TF.
        if backend.survey_map_pose is None:
            self.rotation, self.offset, self.yaw_offset = map_frame(backend.map_origin_world, (0., 0., 0.))
        else:
            from .drive import base_pose
            self.rotation, self.offset, self.yaw_offset = map_frame(base_pose(backend), backend.survey_map_pose)
        stamp = node.get_clock().now().to_msg()
        self.path = [_pose(stamp, p) for p in backend.survey_path]
        if self.path:
            self.path_pub.publish(Path(header=_header(stamp), poses=self.path))
        self.camera_id = self.backend.model.camera("d435i_camera_rgb").id
        self.renderer = None
        self.last_motion = self.last_image = -math.inf
        self.previous = backend.on_motion
        backend.on_motion = self.on_motion
        self.update()

    def on_motion(self):
        if self.previous:
            self.previous()
        self.update()

    def update(self):
        now = monotonic()
        if not self.node.context.ok() or now - self.last_motion < 0.12:
            return
        self.last_motion = now
        data = self.backend.data
        base = data.body("base_link")
        x, y, _ = self.rotation @ base.xpos + self.offset
        yaw = math.atan2(base.xmat[3], base.xmat[0]) + self.yaw_offset
        stamp = self.node.get_clock().now().to_msg()
        pose = _pose(stamp, (x, y, yaw))
        self.tf.sendTransform(_base_tf(stamp, pose))
        if not self.path or math.hypot(x - self.path[-1].pose.position.x,
                                       y - self.path[-1].pose.position.y) >= 0.035:
            self.path.append(pose)
            self.path_pub.publish(Path(header=_header(stamp), poses=self.path))

        arrow = _marker(stamp, "Stretch", 0, Marker.ARROW, (0.2, 1., .33))
        arrow.pose = pose.pose
        arrow.scale.x, arrow.scale.y, arrow.scale.z = .65, .23, .22
        markers = [arrow]
        for index, (name, body_name) in enumerate(STOCK_BODIES.items()):
            ox, oy, oz = self.rotation @ data.body(body_name).xpos + self.offset
            color = (.35, .94, .95)
            point = _marker(stamp, "course objects", index, Marker.SPHERE, color, (ox, oy, oz))
            point.scale.x = point.scale.y = point.scale.z = .075
            markers.extend([point, _label(stamp, "object names", index, name,
                                          (ox, oy, oz + .13), color, .15)])
        self.nav.publish(MarkerArray(markers=markers))
        if self.camera_pub.get_subscription_count() and now - self.last_image >= 0.5:
            self.last_image = now
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.backend.model, height=240, width=320)
            opts = mujoco.MjvOption()
            opts.geomgroup[3] = 0
            opts.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
            self.renderer.update_scene(data, camera="d435i_camera_rgb", scene_option=opts)
            # MuJoCo optical convention -> upright optical frame after the
            # camera's clockwise quarter-turn, then rotate world into map axes.
            orientation = data.cam_xmat[self.camera_id].reshape(3, 3)
            camera_quarter_turn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
            optical_in_map = self.rotation @ orientation @ np.diag([1, -1, -1]) @ camera_quarter_turn
            camera_tf = TransformStamped(header=_header(stamp), child_frame_id="pliny_camera_optical")
            q = camera_tf.transform.rotation
            q.x, q.y, q.z, q.w = map(float, Rotation.from_matrix(optical_in_map).as_quat())
            xyz = camera_tf.transform.translation
            xyz.x, xyz.y, xyz.z = self.rotation @ data.cam_xpos[self.camera_id] + self.offset
            self.tf.sendTransform(camera_tf)
            rgb = np.rot90(self.renderer.render(), -1).copy()
            h, w = rgb.shape[:2]
            self.camera_pub.publish(Image(header=_header(stamp, "pliny_camera_optical"),
                                          height=h, width=w, encoding="rgb8", step=w * 3,
                                          data=rgb.tobytes()))

    def close(self):
        self.backend.on_motion = self.previous
        if self.renderer:
            self.renderer.close()
