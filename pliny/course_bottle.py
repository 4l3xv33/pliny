"""Closed-loop grasp and release of the free water bottle in the instructor scene."""
import numpy as np
import mujoco


def position_gripper(robot, target, pitch):
    # Estimate the local actuator Jacobian by forward kinematics on a scratch state.
    model, data = robot.model, robot.data
    scratch = mujoco.MjData(model)
    target = np.array(target)
    arm = [model.jnt_qposadr[model.joint(f"joint_arm_l{i}").id] for i in range(4)]
    yaw = model.jnt_qposadr[model.joint("joint_wrist_yaw").id]
    lift = model.jnt_qposadr[model.joint("joint_lift").id]
    names = ("arm", "wrist_yaw", "lift")
    for _ in range(12):
        center = robot.body_pos("link_grasp_center")
        error = target - center
        if np.linalg.norm(error) < .008:
            return
        jac = np.zeros((3, 3))
        scratch.qpos[:] = data.qpos
        mujoco.mj_kinematics(model, scratch)
        ref = scratch.body("link_grasp_center").xpos.copy()
        for column, (indices, scale) in enumerate(((arm, .25), ([yaw], 1), ([lift], 1))):
            scratch.qpos[:] = data.qpos
            scratch.qpos[indices] += .001 * scale
            mujoco.mj_kinematics(model, scratch)
            jac[:, column] = (scratch.body("link_grasp_center").xpos - ref) / .001
        delta = np.linalg.lstsq(jac, error, rcond=.015)[0]
        settings = {}
        for name, change, limit in zip(names, delta, (.12, .45, .12)):
            low, high = model.actuator(name).ctrlrange
            settings[name] = float(np.clip(data.actuator(name).ctrl[0] + np.clip(change, -limit, limit), low, high))
        robot.motion(.5, wrist_pitch=pitch, **settings)
    err = np.linalg.norm(target - robot.body_pos("link_grasp_center"))
    if err > .022:
        raise RuntimeError(f"Water bottle approach missed the target by {err:.3f} m")


def grasp_bottle(robot):
    start = robot.body_pos("distr_counter_main")
    pitch = -.65
    robot.motion(1.5, lift=1.08, arm=0, wrist_yaw=0, wrist_pitch=pitch, gripper=.04)
    position_gripper(robot, start + [0, 0, .18], pitch)
    # Insert past the bottle center so the lower body seats between the
    # inner fingers as well as the rubber tips.
    yaw = robot.stations[robot.station][0][2]
    target = start + [.035 * np.sin(yaw), -.035 * np.cos(yaw), .040]
    position_gripper(robot, target, pitch)
    robot.motion(1.2, gripper=-.006)
    robot.motion(2.0, lift=1.08)
    gain = robot.body_pos("distr_counter_main")[2] - start[2]
    if not robot.carried() or gain < .045:
        raise RuntimeError(f"Bottle lift failed: {gain:.3f} m, contacts {robot.contacts()}")
    # Tip the wrist just enough to clear the basin rim, then retract slowly
    # underneath the fixture above the sink.
    for angle in (-.50, -.32, -.22):
        robot.motion(.55, wrist_pitch=angle)
    extension = float(robot.data.actuator("arm").ctrl[0])
    for opening in np.linspace(extension, .035, 22):
        robot.motion(.16, arm=float(opening))
        if not robot.carried():
            raise RuntimeError("Bottle slipped during retraction from its support")
    # Tilt the retracted wrist upward while the pads retain the bottle. This
    # seats the tall bottle against the inner fingers through corridor turns.
    for step in range(1, 19):
        robot.motion(.15, wrist_pitch=-.22 + (.85 + .22) * step / 18, gripper=-.012)
    robot.motion(1., lift=.90)
    if not robot.carried():
        raise RuntimeError("Water bottle slipped while moving into the carry position")
    robot.held = True
    robot.held_marker_height = float(start[2] - robot.stations[robot.station][1][2])
    return {"lift_m": float(gain), "contacts": sorted(robot.contacts())}


def place_bottle(robot, station):
    target = np.array(robot.stations[station][1], dtype=float)
    # Keep the bottle in its supported travel attitude while reaching over the
    # destination. Interpolate the bottle pose to avoid jolting the narrow neck.
    pitch = .85
    start = robot.body_pos(robot.jar_body)
    hover = target.copy()
    hover[2] += .13
    for step in range(1, 17):
        current = robot.body_pos(robot.jar_body)
        offset = start + (hover - start) * step / 16 - current
        position_gripper(robot, robot.body_pos("link_grasp_center") + offset, pitch)
        if not robot.carried():
            raise RuntimeError("Water bottle slipped before reaching the placement surface")
    support = robot.stations[station][2]
    for _ in range(9):
        if any(geom == support for _, geom in robot.contacts()):
            break
        pos = robot.body_pos(robot.jar_body)
        center = robot.body_pos("link_grasp_center")
        center[:2] += target[:2] - pos[:2]
        center[2] -= .014
        position_gripper(robot, center, pitch)
    robot.motion(.8, gripper=.04)
    robot.motion(1., lift=min(1.08, robot.data.actuator("lift").ctrl[0] + .12))
    robot.motion(1.4, arm=.03)
    robot.motion(1.)
    result = robot.check_support(station, precise=True)
    if not result["verified"]:
        raise RuntimeError(f"Bottle release did not settle on {station}: {result}")
    robot.held = False
    robot.held_marker_height = None
    return result
