"""Closed-loop differential drive over MuJoCo wheel actuators."""

from math import atan2, cos, dist, sin


def base_pose(physics):
    body = physics.data.body("base_link")
    rotation = body.xmat.reshape(3, 3)
    return float(body.xpos[0]), float(body.xpos[1]), atan2(rotation[1, 0], rotation[0, 0])


def _wrap(angle):
    return atan2(sin(angle), cos(angle))


def _limit(value, bound):
    return max(-bound, min(bound, value))


def follow_route(physics, route, final_yaw):
    """Follow ordered world-frame XY points; stop the wheels on every exit.

    Wheel encoders/base pose are read from the simulator. A short turn in place
    precedes forward motion if a goal is behind the current heading.
    """
    if not route:
        raise ValueError("A navigation route needs at least one waypoint")
    start = base_pose(physics)
    previous_xy = start[:2]
    travelled = 0.0
    initial_time = float(physics.data.time)
    path = [list(start[:2])]
    tick = 0.18

    def drive(v, omega):
        nonlocal previous_xy, travelled
        # Stretch's velocity actuators have a 3:1 gear and a .0508 m wheel.
        scale = 3.0 / 0.0508
        left, right = (v - .17035 * omega) * scale, (v + .17035 * omega) * scale
        rescale = max(1., abs(left) / 6., abs(right) / 6.)
        physics.motion(tick, left_wheel_vel=left/rescale, right_wheel_vel=right/rescale)
        xy = base_pose(physics)[:2]
        travelled += dist(xy, previous_xy)
        previous_xy = xy
        if dist(xy, path[-1]) >= .45:
            path.append(list(xy))

    try:
        for i, target in enumerate(route):
            tolerance = .023 if i == len(route) - 1 else .055
            best_distance = dist(base_pose(physics)[:2], target)
            deadline = physics.data.time + 80 + 45 * best_distance
            last_progress = physics.data.time
            while True:
                x, y, yaw = base_pose(physics)
                distance = dist((x, y), target)
                if distance <= tolerance:
                    break
                if distance < best_distance - .025:
                    best_distance, last_progress = distance, physics.data.time
                if physics.data.time > deadline or physics.data.time - last_progress > 45:
                    raise RuntimeError(f"Drive stalled at ({x:.3f}, {y:.3f}, yaw {yaw:.3f}), "
                                       f"{distance:.3f} m from waypoint {target}")
                error = _wrap(atan2(target[1] - y, target[0] - x) - yaw)
                linear = 0.0 if abs(error) > .40 else min(.097, max(.034, .55 * distance))
                # Wheel friction creates a deadband at low commands.
                turn = _limit(1.6 * error, .54)
                if linear == 0 and abs(turn) < .27:
                    turn = .27 if error > 0 else -.27
                drive(linear, turn)
        deadline = physics.data.time + 45
        while True:
            yaw_error = _wrap(final_yaw - base_pose(physics)[2])
            if abs(yaw_error) <= .026:
                break
            if physics.data.time >= deadline:
                raise RuntimeError(f"Base docking yaw stalled {yaw_error:.3f} radians from goal")
            turn = max(.15, min(.54, 1.6 * abs(yaw_error)))
            drive(0.0, turn if yaw_error > 0 else -turn)
    finally:
        physics.motion(.30, left_wheel_vel=0, right_wheel_vel=0)
    final = base_pose(physics)
    position_error = dist(final[:2], route[-1])
    yaw_error = abs(_wrap(final[2] - final_yaw))
    if position_error > .05 or yaw_error > .07:
        raise RuntimeError(f"Base missed station by {position_error:.3f} m, {yaw_error:.3f} rad")
    return {"wheel_distance_m": round(travelled, 4), "duration_sim_s": round(physics.data.time - initial_time, 2),
            "waypoints_xy_m": [list(p) for p in route], "base_track_xy_m": [*path, list(final[:2])],
            "final_base_xy_yaw": list(final), "position_error_m": position_error, "yaw_error_rad": yaw_error}
