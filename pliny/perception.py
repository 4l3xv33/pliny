"""Locate the course jar by reading its 50 mm ArUco marker from camera pixels."""

import math

import cv2
import numpy as np


class MarkerNotVisible(ValueError):
    """The camera has no unambiguous usable view of the requested marker."""


class AmbiguousMarker(MarkerNotVisible):
    """Multiple visible objects use the requested marker ID."""


def _detect_corners(gray, marker_id):
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
    modern = hasattr(aruco, "ArucoDetector")
    parameters = aruco.DetectorParameters() if modern else aruco.DetectorParameters_create()
    parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 2
    if modern:
        detector = aruco.ArucoDetector(dictionary, parameters).detectMarkers
    else:
        def detector(frame):
            return aruco.detectMarkers(frame, dictionary, parameters=parameters)

    # At an oblique angle the short edge may occupy only a few pixels. Upsampling
    # helps OpenCV decode the border without altering the camera calibration.
    for scale in (1, 2):
        frame = gray if scale == 1 else cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
        corners, ids, _ = detector(frame)
        matches = [] if ids is None else np.flatnonzero(ids.ravel() == marker_id)
        if len(matches) > 1:
            raise AmbiguousMarker(f"Multiple copies of marker {marker_id} visible")
        if len(matches) == 1:
            pixels = corners[matches[0]].reshape(4, 2).astype(np.float64)
            return (pixels + 0.5) / scale - 0.5
    raise MarkerNotVisible(f"Marker {marker_id} is outside view or unreadable")


def detect_jar(rgb, camera_matrix, camera_to_world, depth=None):
    """Return the marker center in world meters. The camera uses optical XYZ.

    RGB is uint8 and undistorted. Optional aligned depth is optical-axis depth
    in meters. With RGB alone the metric scale comes from the marker itself.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an undistorted uint8 RGB frame")
    intrinsics = np.asarray(camera_matrix, dtype=np.float64)
    extrinsics = np.asarray(camera_to_world, dtype=np.float64)
    if (intrinsics.shape != (3, 3) or extrinsics.shape != (4, 4) or
            not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all() or
            min(intrinsics[0, 0], intrinsics[1, 1]) <= 0):
        raise ValueError("Expected valid camera intrinsics and optical-to-world transform")
    corners = _detect_corners(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100)
    half = 0.025
    reference = np.array([[-half, half, 0], [half, half, 0],
                          [half, -half, 0], [-half, -half, 0]])
    ok, rotation, translation = cv2.solvePnP(
        reference, corners, intrinsics, None, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok or translation is None:
        raise MarkerNotVisible("Cannot recover the marker's pose from its corners")
    optical = translation.ravel()
    if not np.isfinite(optical).all() or optical[2] <= 0:
        raise MarkerNotVisible("Marker corners do not define a valid camera pose")
    projected, _ = cv2.projectPoints(reference, rotation, translation, intrinsics, None)
    residual = np.linalg.norm(projected.reshape(4, 2) - corners, axis=1)
    if np.max(residual) > 3:
        raise MarkerNotVisible("Marker fit exceeds the 3-pixel corner error limit")

    if depth is not None:
        if depth.shape != rgb.shape[:2]:
            raise ValueError("Depth must be aligned to the RGB frame")
        # Obtain the perspective-correct center from the intersection of the
        # marker diagonals, rather than averaging its foreshortened corners.
        points = np.column_stack((corners, np.ones(4)))
        center = np.cross(np.cross(points[0], points[2]), np.cross(points[1], points[3]))
        u, v = center[:2] / center[2]
        x, y = round(u), round(v)
        near_center = depth[max(0, y-1):y+2, max(0, x-1):x+2]
        valid = near_center[np.isfinite(near_center) & (near_center > 0)]
        # Reject far-plane/background returns before accepting measured depth.
        if valid.size:
            z = float(np.median(valid))
            if abs(z - optical[2]) > max(0.12, 0.35 * optical[2]):
                raise MarkerNotVisible("Marker size and depth disagree")
            optical = np.linalg.solve(intrinsics, [u, v, 1.0]) * z
    return extrinsics[:3, :3] @ optical + extrinsics[:3, 3]


def detect_mujoco_jar(model, data, renderer=None, camera_name="d435i_camera_rgb"):
    """Take aligned RGB-D observations with the Stretch head camera."""
    if renderer is None:
        import mujoco

        with mujoco.Renderer(model, height=480, width=640) as owned_renderer:
            return detect_mujoco_jar(model, data, owned_renderer, camera_name)
    camera_id = model.camera(camera_name).id
    renderer.update_scene(data, camera=camera_name)
    renderer.disable_depth_rendering()
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    height, width = rgb.shape[:2]
    focal = (height * 0.5) / math.tan(math.radians(model.cam_fovy[camera_id]) * 0.5)
    intrinsics = np.array([[focal, 0, (width-1)/2], [0, focal, (height-1)/2], [0, 0, 1]])
    optical_to_world = np.eye(4)
    # MuJoCo cameras look along local -Z with Y up. Optical axes have Y down/Z forward.
    optical_to_world[:3, :3] = data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1, -1, -1])
    optical_to_world[:3, 3] = data.cam_xpos[camera_id]
    return detect_jar(rgb, intrinsics, optical_to_world, depth)


def observe_station_marker(physics):
    """Try the current view first, then scan a bounded shelf area from this base pose."""
    try:
        return physics.observe_marker()
    except AmbiguousMarker:
        raise
    except MarkerNotVisible:
        pass
    axes = ("head_pan", "head_tilt")
    initial = np.array([physics.data.joint("joint_" + axis).qpos[0] for axis in axes])
    limits = np.array([physics.model.joint("joint_" + axis).range for axis in axes])
    observed = False
    try:
        # Adjacent views overlap in the D435i head camera's field of view.
        for tilt in (0, .24, -.24):
            for pan in (0, -.32, .32, -.64, .64):
                if pan == 0 and tilt == 0:
                    continue
                target = np.clip(initial + [pan, tilt], limits[:, 0], limits[:, 1])
                physics.motion(.8, **dict(zip(axes, target)))
                try:
                    marker = physics.observe_marker()
                except AmbiguousMarker:
                    raise
                except MarkerNotVisible:
                    continue
                observed = True
                return marker
    finally:
        if not observed:
            physics.motion(.8, **dict(zip(axes, initial)))
    raise MarkerNotVisible("Jar marker 100 was unreadable throughout the pickup-station head scan")


def jar_support(marker_xyz, supports):
    """Assign the upright observed jar to one known horizontal support, or fail.

    Supports map symbolic station IDs to (minimum XYZ, maximum XYZ) world bounds.
    The course jar marker sits about 6.5 cm above its support when the jar is upright.
    """
    marker = np.asarray(marker_xyz, dtype=float)
    if marker.shape != (3,) or not np.all(np.isfinite(marker)):
        raise MarkerNotVisible("Jar localization did not yield a finite 3-D position")
    possible = []
    error_xy, error_z = .012, .022
    for name, (lower, upper) in supports.items():
        low = np.asarray(lower, dtype=float)
        high = np.asarray(upper, dtype=float)
        if (low.shape != (3,) or high.shape != (3,) or not np.all(np.isfinite([low, high]))
                or np.any(low > high)):
            raise ValueError(f"Invalid bounds for support {name!r}")
        if abs(marker[2] - high[2] - .065) > error_z:
            continue
        near = np.all(marker[:2] >= low[:2] - error_xy) and np.all(marker[:2] <= high[:2] + error_xy)
        inside = np.all(marker[:2] > low[:2] + error_xy) and np.all(marker[:2] < high[:2] - error_xy)
        if near:
            possible.append((name, inside))
    if len(possible) != 1 or not possible[0][1]:
        raise MarkerNotVisible("Observed jar cannot be assigned to one known support with confidence")
    return possible[0][0]
