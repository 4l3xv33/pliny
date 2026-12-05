"""Run a single independently verifiable skill on an existing course ROS simulator."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile

from .planning import PlanningError, ground_command


def select_skill(command, world):
    """Ground via the main command interface before opening any ROS resources."""
    goal = ground_command(command, world)
    if goal[0] == "robot_carrying":
        item = goal[1]
        marker = world["items"][item].get("marker_id", 100 if item == "jam-jar" else None)
        if marker != 100:
            raise PlanningError("The installed cs685_cv grasp is calibrated for the jam jar with marker 100.")
        return "grasp", {"item": item, "marker_id": marker}
    if goal[0] == "robot-at":
        station = goal[1]
        pose = world["stations"][station].get("ros_map_pose")
        if (not isinstance(pose, list) or len(pose) != 3
                or any(isinstance(n, bool) or not isinstance(n, (float, int)) or not math.isfinite(n) for n in pose)):
            raise PlanningError(f"Station {station!r} needs ros_map_pose [x_m, y_m, yaw_rad] in the current Nav2 map.")
        return "navigate", {"station": station, "pose": pose}
    raise PlanningError("The ROS bridge verifies one skill per request. Use 'pick up the jam jar' or 'go to STATION'.")


def verify_lift(before, after, hand_distance):
    """Check independent ArUco/TF measurements taken on both sides of the grasp."""
    dz = after[2] - before[2]
    if not all(math.isfinite(v) for v in (*before, *after, hand_distance)) or dz < 0.06 or not 0 <= hand_distance <= 0.13:
        raise PlanningError(f"Grasp unverified: marker height change {dz:.3f} m, marker-to-gripper distance {hand_distance:.3f} m.")
    return {"marker_before_odom_m": before, "marker_after_odom_m": after,
            "marker_lift_m": dz, "marker_to_gripper_m": hand_distance}


def verify_arrival(goal, measured):
    err_xy = math.dist(measured[:2], goal[:2])
    delta = measured[2] - goal[2]
    err_yaw = abs(math.atan2(math.sin(delta), math.cos(delta)))
    if not all(math.isfinite(v) for v in (*goal, *measured)) or err_xy > 0.15 or err_yaw > 0.20:
        raise PlanningError(f"Arrival unverified: position error {err_xy:.3f} m, yaw error {err_yaw:.3f} rad.")
    return {"target_map_pose": goal, "measured_map_pose": measured,
            "xy_error_m": err_xy, "yaw_error_rad": err_yaw}


def run_ros_command(command, world, timeout=90):
    skill, params = select_skill(command, world)
    if not math.isfinite(timeout) or timeout <= 0:
        raise PlanningError("ROS timeout must be a positive number of seconds.")
    try:
        from .ros_runtime import execute
    except ImportError as failure:
        raise PlanningError("Source /opt/ros/humble/setup.bash and the cs685_cv workspace install/setup.bash first.") from failure

    # One bridge may command a given local domain at a time. The kernel releases
    # this lock on exception, timeout, or process exit.
    domain = int(os.environ.get("ROS_DOMAIN_ID", 0))
    lock_root = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
    lock = lock_root / f"pliny-ros-{os.getuid()}-{domain}.lock"
    fd = os.open(lock, os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT, 0o600)
    with os.fdopen(fd, "w") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as failure:
            raise PlanningError(f"Another PLINY bridge controls ROS domain {domain}.") from failure
        evidence = execute(skill, params, timeout)
    return {"command": command, "skill": skill, **params, **evidence}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True, help="PLINY semantic world JSON")
    parser.add_argument("--timeout", type=float, default=90, help="wall-clock seconds for the complete skill")
    parser.add_argument("command", help="one quoted household request")
    args = parser.parse_args(argv)
    try:
        evidence = run_ros_command(args.command, json.loads(args.world.read_text(encoding="utf-8")), args.timeout)
    except (PlanningError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"ROS skill failed: {error}\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
