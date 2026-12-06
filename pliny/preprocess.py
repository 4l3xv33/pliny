"""Explore a simulated house and ground local model observations in a metric map."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np

from .perception import MarkerNotVisible, detect_jar
from .pipeline import write_json
from .semantic_map import SemanticMap, localize


def record_view(sim, controller, folder, step, views, head_pan):
    rgb, depth, K, base = sim.camera(head_pan=head_pan)
    # A head sweep brakes the base. Account for the final encoder motion before
    # registering this particular exposure in map coordinates.
    controller.observe(*sim.observe(), sim.lidar_origin)
    controller.observe_floor(depth, K, base)
    pose = controller.pose
    name = f"view-{len(views):04}"
    # Store axial depth losslessly to millimetre precision; zero denotes invalid.
    valid = np.isfinite(depth) & (depth > 0) & (depth < 65)
    mm = np.zeros(depth.shape, dtype=np.uint16)
    mm[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
    for suffix, pixels in [("rgb", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), ("depth", mm)]:
        if not cv2.imwrite(str(folder / f"{name}-{suffix}.png"), pixels):
            raise OSError(f"Could not save {name}-{suffix}.png")
    view = dict(
        name=name,
        step=step,
        pose=np.asarray(pose).tolist(),
        intrinsics=K.tolist(),
        base_from_optical=base.tolist(),
    )
    views.append(view)
    return view, rgb, mm.astype(np.float32) / 1000.0


def new_viewpoint(pose, views):
    for view in reversed(views):
        x, y, yaw = view["pose"]
        if math.hypot(pose[0] - x, pose[1] - y) < 1.35 and math.cos(pose[2] - yaw) > 0.42:
            return False
    return True


class Perception:
    def __init__(self, device, out):
        from .vision import LocalVision
        from .surface_cloud import SurfaceCloud

        self.models = LocalVision(device=device)
        self.mask_dir = out / "masks"
        self.mask_dir.mkdir(exist_ok=True)
        self.memory = SemanticMap()
        self.cloud = SurfaceCloud()
        self.frames = []

    def observe(self, view, rgb, depth):
        start = time.monotonic()
        predictions = self.models.predict(rgb)
        if not cv2.imwrite(
            str(self.mask_dir / (view["name"] + ".png")), self.models.last_segmentation
        ):
            raise OSError("Could not save semantic mask")
        self.cloud.add(
            rgb,
            depth,
            self.models.last_segmentation,
            self.models.last_confidence,
            np.asarray(view["intrinsics"]),
            np.asarray(view["base_from_optical"]),
            view["pose"],
        )
        observations = []
        for prediction in predictions:
            point = localize(
                prediction,
                depth,
                np.asarray(view["intrinsics"]),
                np.asarray(view["base_from_optical"]),
                view["pose"],
            )
            obs = {k: v for k, v in prediction.items() if k != "pixels_uv"}
            obs["frame"] = view["name"]
            if point is not None:
                obs.update(point)
                obs["track"] = self.memory.add(obs)
            observations.append(obs)
        # The course marker is an independent identity cue for the jar. Keep
        # its measurements distinct from the pretrained models' own predictions.
        base = np.asarray(view["base_from_optical"])
        x, y, yaw = view["pose"]
        c, s = math.cos(yaw), math.sin(yaw)
        map_from_base = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])
        try:
            jar = detect_jar(rgb, view["intrinsics"], map_from_base @ base, depth)
        except MarkerNotVisible:
            pass
        else:
            observations.append(
                dict(
                    source="aruco-100", label="jam-jar", frame=view["name"], position_m=jar.tolist()
                )
            )
        self.frames.append(
            dict(
                view=view["name"],
                seconds=round(time.monotonic() - start, 3),
                predictions=observations,
            )
        )

    def save(self, out):
        write_json(
            out / "semantic-map.json",
            dict(
                coordinate_frame="map, metres; origin at start, x forward, y left, z up",
                models=self.models.metadata,
                frames=self.frames,
                tracks=self.memory.tracks,
            ),
        )

        self.cloud.save(out)
        self.write_handoff(out)

    def write_handoff(self, out):
        exploration = json.loads((out / "exploration.json").read_text())
        marker_views = [
            obs
            for frame in self.frames
            for obs in frame["predictions"]
            if obs["source"] == "aruco-100"
        ]
        write_json(
            out / "step4-input.json",
            {
                "coordinate_frame": "map: metres; start at (0,0); x initially forward, y left, z up",
                "map": "map.yaml",
                "trajectory": "trajectory.json",
                "exploration": exploration["stats"],
                "exploration_status": exploration["status"],
                "camera_views": "views.json",
                "observations": "semantic-map.json",
                "image_directory": "frames",
                "segformer_masks": "masks",
                "semantic_point_cloud": "semantic-surfaces.ply",
                "interpretation": "Candidate labels and measured visible patches can repeat or conflict across views.",
                "candidates": self.memory.tracks,
                "course_marker_observations": marker_views,
            },
        )


def save_route_preview(out, controller, path):
    grid = controller.grid
    y, x = np.where(grid >= 0)
    if not len(x):
        return
    x0, x1 = max(0, x.min() - 4), min(grid.shape[1], x.max() + 5)
    y0, y1 = max(0, y.min() - 4), min(grid.shape[0], y.max() + 5)
    cells = grid[y0:y1, x0:x1]
    base = np.where(cells < 0, 170, np.where(cells == 0, 250, 36)).astype(np.uint8)
    image = cv2.resize(
        cv2.cvtColor(base[::-1], cv2.COLOR_GRAY2BGR),
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_NEAREST,
    )
    xy = np.floor((np.asarray(path)[:, :2] - controller.origin) / controller.resolution)
    pixels = (np.column_stack((xy[:, 0] - x0, y1 - 1 - xy[:, 1])) * 4 + 2).astype(np.int32)
    cv2.polylines(image, [pixels], False, (176, 104, 23), 2, cv2.LINE_AA)
    cv2.circle(image, tuple(pixels[0]), 6, (39, 155, 48), -1)
    cv2.circle(image, tuple(pixels[-1]), 5, (28, 71, 206), -1)
    if not cv2.imwrite(str(out / "mapped-route.png"), image):
        raise OSError("Could not save the mapped route")


def position_errors(path, views, truth):
    # Each control interval and each actuated camera exposure advances physics.
    # Match the beginning-of-tick SLAM poses to their evaluation-only samples.
    steps = np.arange(len(path))
    view_steps = [v["step"] for v in views]
    indices = steps + np.searchsorted(view_steps, steps, side="left")
    actual = np.asarray(truth["true_path_map_xy"])[indices]
    errors = np.linalg.norm(actual - np.asarray(path)[:, :2], axis=1)
    return dict(
        rmse_m=float(np.sqrt(np.mean(errors**2))),
        max_m=float(errors.max()),
        final_m=float(errors[-1]),
    )


def save_progress(out, controller, views, path, layout, step, status, map_origin_world):
    controller.save(out)
    write_json(out / "views.json", views)
    write_json(out / "trajectory.json", path)
    write_json(out / "exploration.json", dict(status=status, steps=step, views=len(views),
                                               stats=controller.stats(), layout=layout,
                                               map_origin_world=map_origin_world))


def explore(out, layout, max_steps, perception, jar_marker=True, *, live=None, controller=None):
    os.environ.setdefault("MUJOCO_GL", "egl")
    from .explore_sim import ExploreSim
    from .exploration import FrontierExplorer

    # The live mapper needs only sensor data. Course-only ground-truth fixtures
    # and floor names are used by the standalone evaluation workflow.
    evaluate = live is None
    sim = ExploreSim(layout=layout, jar_marker=jar_marker, evaluate=evaluate)
    try:
        # The stowed Stretch collision geometry extends 0.31 m from its base.
        if controller is None:
            controller = FrontierExplorer(resolution=0.05)
        views, path = [], []
        camera_dir = out / "frames"
        camera_dir.mkdir()
        if live is not None:
            live.start(sim, controller, perception)
        stopped = False
        for step in range(max_steps + 1):
            odom, points, hits = sim.observe()
            controller.observe(odom, points, hits, sim.lidar_origin)
            pose = np.asarray(controller.pose).tolist()
            path.append(pose)
            stopped = live is not None and not live.running()
            if not stopped and new_viewpoint(pose, views):
                for pan in (-1.45, 0.0, 1.15):
                    view, rgb, depth = record_view(sim, controller, camera_dir, step, views, pan)
                    if perception:
                        perception.observe(view, rgb, depth)
                    if live is not None:
                        if not live.running():
                            stopped = True
                            break
                        live.view(view, rgb, perception)
            if stopped:
                break
            v, w = controller.command()
            if live is not None:
                live.tick(controller, path, perception, step)
            if controller.done or step == max_steps:
                break
            if step % 100 == 0:
                save_progress(out, controller, views, path, layout, step, "exploring", sim._start.tolist())
                print(
                    f"Scan {step}, {len(views)} RGB-D views, pose {np.round(pose, 2)}", flush=True
                )
            sim.step(v, w, 0.6)
        finished = controller.done and controller.reason == "no_reachable_frontiers"
        status = "finished" if finished else (controller.reason if controller.done else "step_limit")
        if stopped:
            status = "stopped"
        save_progress(out, controller, views, path, layout, step, status, sim._start.tolist())
        save_route_preview(out, controller, path)
        if evaluate:
            truth = sim.evaluate()
            truth["jar_marker_mounted"] = jar_marker
            rows, cols = np.where(controller.grid >= 0)
            known = np.column_stack((cols + 0.5, rows + 0.5)) * controller.resolution + controller.origin
            truth["map_coverage"] = sim.coverage(known, controller.resolution)
            rows, cols = np.where(controller.grid == 0)
            free = np.column_stack((cols + 0.5, rows + 0.5)) * controller.resolution + controller.origin
            truth["free_space_coverage"] = sim.coverage(free, controller.resolution)
            truth["localization_error"] = position_errors(path, views, truth)
            write_json(out / "evaluation.json", truth)
        if perception:
            perception.save(out)
        if live is not None:
            if status == "finished" and layout == "course":
                from .course_handoff import save_course_state
                sim.step(0., 0., 0.4)
                save_course_state(out, sim, controller.pose)
            live.finish(controller, path, perception, status)
        return finished
    finally:
        if live is not None:
            live.close_viewer()
        sim.close()


def replay(out, perception):
    for view in json.loads((out / "views.json").read_text()):
        prefix = out / "frames" / view["name"]
        image = cv2.imread(f"{prefix}-rgb.png")
        depth = cv2.imread(f"{prefix}-depth.png", cv2.IMREAD_UNCHANGED)
        if image is None or depth is None:
            raise ValueError(f"Incomplete RGB-D capture at {prefix}")
        perception.observe(
            view, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), depth.astype(np.float32) / 1000.0
        )
    perception.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["run", "capture", "perceive"],
        help="Explore with vision, explore and record only, or process recorded frames",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", choices=["course", "original", "rearranged"], default="course")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument(
        "--no-jar-marker", action="store_true", help="Remove the lid tag before run or capture"
    )
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.mode == "perceive":
        if args.no_jar_marker:
            parser.error("The recorded RGB images already determine the marker condition")
        replay(args.out, Perception(args.device, args.out))
        return 0
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        vision = Perception(args.device, args.out) if args.mode == "run" else None
        finished = explore(args.out, args.layout, args.max_steps, vision, not args.no_jar_marker)
        return 0 if finished else 2
    except Exception as exc:
        write_json(args.out / "error.json", {"mode": args.mode, "error": str(exc)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
