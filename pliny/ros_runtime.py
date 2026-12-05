"""ROS Humble implementation loaded only by the optional course ROS bridge."""

import math
import os
from statistics import median
import time

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from cs685_cv.grab_jar import JarPickup
from geometry_msgs.msg import PointStamped
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_geometry_msgs import do_transform_point
from tf2_ros import TransformException
from trajectory_msgs.msg import JointTrajectoryPoint

from .planning import PlanningError
from .ros_bridge import verify_arrival, verify_lift


DRIVER = "stretch_mujoco_driver"
ARM_ACTION = "/stretch_controller/follow_joint_trajectory"
NAV_ACTION = "/navigate_to_pose"


class BoundedArm:
    """Provide the milestone routine's wait_for_server with a wall-clock deadline."""
    def __init__(self, client, node):
        self.client = client
        self.node = node

    def wait_for_server(self):
        self.node.until(self.client.server_is_ready, "trajectory action server")


class CourseBridge(JarPickup):
    """Reuse the installed jar-grasp sequence and kinematics with checked actions."""
    def __init__(self, timeout):
        super().__init__()
        self.deadline = time.monotonic() + timeout
        self.trajectory = BoundedArm(self.trajectory, self)
        self.before = None

    def until(self, ready, purpose):
        while rclpy.ok():
            result = ready()
            if result:
                return result
            left = self.deadline - time.monotonic()
            if left <= 0:
                break
            rclpy.spin_once(self, timeout_sec=min(0.06, left))
        raise PlanningError(f"Timed out waiting for {purpose} on the local course simulator.")

    def wait(self, condition):
        # JarPickup's geometry yields a nonempty tuple, and its joint checks
        # yield True or None. Both use the same overall monotonic deadline.
        return self.until(condition, "measured joint state or grasp geometry")

    def _owner(self, topic, expected):
        publishers = self.get_publishers_info_by_topic(topic)
        return len(publishers) == 1 and (publishers[0].node_name, publishers[0].node_namespace) == (expected, "/")

    def preflight(self, skill):
        if not self.get_parameter("use_sim_time").value:
            raise PlanningError("A simulator clock is required.")
        topic, owner = (ARM_ACTION, DRIVER) if skill == "grasp" else (NAV_ACTION, "bt_navigator")
        def correct_graph():
            return (self._owner("/clock", DRIVER) and self._owner("/stretch/joint_states", DRIVER)
                    and self._owner(topic + "/_action/status", owner))
        self.until(correct_graph, f"{DRIVER} clock/joints and {owner} action ownership")
        if ("grab_jar", "/") in self.get_node_names_and_namespaces():
            raise PlanningError("The milestone grab_jar node is already running. Start only the simulator and detector.")
        if skill == "navigate":
            legacy = {"autonomous_explorer", "explorer", "kitchen_item_traveler"}
            if any(name in legacy for name, _ in self.get_node_names_and_namespaces()):
                raise PlanningError("An autonomous travel node already owns navigation. Run SLAM and Nav2 alone.")
        start = self.get_clock().now().nanoseconds
        self.until(lambda: self.get_clock().now().nanoseconds > start, "advancing simulation time")

    def _action(self, client, goal, description):
        self.until(client.server_is_ready, f"{description} server")
        sent = client.send_goal_async(goal)
        self.until(sent.done, f"acceptance of {description}")
        handle = sent.result()
        if handle is None or not handle.accepted:
            raise PlanningError(f"Server rejected {description}.")
        result = handle.get_result_async()
        try:
            self.until(result.done, f"completion of {description}")
        except (PlanningError, KeyboardInterrupt):
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel, timeout_sec=0.5)
            raise
        response = result.result()
        if response is None or response.status != GoalStatus.STATUS_SUCCEEDED:
            raise PlanningError(f"Action {description} failed: status {getattr(response, 'status', None)}.")
        return response.result

    def move(self, description, positions):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(positions)
        goal.trajectory.points = [JointTrajectoryPoint(positions=list(positions.values()),
                                                      time_from_start=Duration(seconds=2).to_msg())]
        result = self._action(self.trajectory.client, goal, description)
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise PlanningError(f"Trajectory {description} reported error {result.error_code}: {result.error_string}")

    def _sample_marker(self, include_hand):
        # Samples must advance after entering this phase. Camera stamps can use a
        # different epoch from /clock on the upstream driver. Use camera stamps
        # only with their own TF stream and reject pre-phase/cached samples.
        boundary = Time.from_msg(self.marker.header.stamp).nanoseconds if self.marker else -1
        self.marker = None
        samples = []
        last_stamp = boundary
        def sample():
            nonlocal last_stamp
            if self.marker is None:
                return False
            stamp = Time.from_msg(self.marker.header.stamp)
            if stamp.nanoseconds <= last_stamp:
                return False
            source = self.marker.header.frame_id
            try:
                tf = self.tf.lookup_transform("odom", source, stamp)
                odom = do_transform_point(self.marker, tf).point
                hand_distance = 0.0
                if include_hand:
                    hand_tf = self.tf.lookup_transform("link_grasp_center", source, stamp)
                    hand = do_transform_point(self.marker, hand_tf).point
                    hand_distance = math.sqrt(hand.x**2 + hand.y**2 + hand.z**2)
            except TransformException:
                return False
            xyz = (odom.x, odom.y, odom.z, hand_distance)
            if all(math.isfinite(n) for n in xyz):
                samples.append(xyz)
                last_stamp = stamp.nanoseconds
            return len(samples) >= 5
        self.until(sample, "five fresh TF-transformed observations of ArUco 100")
        return tuple(median(axis) for axis in zip(*samples))

    def observe_jar(self):
        x, y, z, _ = self._sample_marker(include_hand=False)
        self.before = [x, y, z]
        target = PointStamped()
        target.header.frame_id = "odom"
        target.point.x, target.point.y, target.point.z = self.before
        return target

    def grasp(self):
        self._sample_marker(include_hand=False)
        # Calls the original cs685_cv sequence and grasp_targets computation
        # with the bounded, acknowledged motion and observation methods above.
        self.run()
        x, y, z, distance = self._sample_marker(include_hand=True)
        return verify_lift(self.before, [x, y, z], distance)

    def navigate(self, pose):
        x, y, yaw = pose
        def latest():
            try:
                return self.tf.lookup_transform("map", "base_link", Time())
            except TransformException:
                return None
        start = self.until(latest, "map to base_link transform")
        initial_stamp = Time.from_msg(start.header.stamp).nanoseconds
        client = ActionClient(self, NavigateToPose, NAV_ACTION)
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self._action(client, goal, NAV_ACTION)
        at_result = latest()
        if at_result is not None:
            initial_stamp = max(initial_stamp, Time.from_msg(at_result.header.stamp).nanoseconds)

        def fresh_pose():
            observed = latest()
            if observed is not None and Time.from_msg(observed.header.stamp).nanoseconds > initial_stamp:
                return observed
            return None
        transform = self.until(fresh_pose, "fresh measured arrival pose").transform
        t, q = transform.translation, transform.rotation
        measured_yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        return verify_arrival(pose, [t.x, t.y, measured_yaw])


def execute(skill, params, timeout):
    if rclpy.ok():
        raise PlanningError("Run the course bridge in its own process and ROS context.")
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    rclpy.init(args=["--ros-args", "-r", "__node:=pliny_course_bridge", "-p", "use_sim_time:=true"])
    node = None
    try:
        node = CourseBridge(timeout)
        node.preflight(skill)
        return node.grasp() if skill == "grasp" else node.navigate(params["pose"])
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
