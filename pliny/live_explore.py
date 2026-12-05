"""Run a single sensor-driven Stretch survey with a MuJoCo viewer and ROS displays."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal

import numpy as np

from .apartment_viewer import open_apartment_viewer
from .pipeline import write_json
from .rooms import RoomMapper
from .saved_map import (
    read_map,
    restore_semantics,
    seed_scan_matcher,
    save_surface_votes,
    save_survey_state,
)


class LiveSurvey:
    def __init__(self, bridge, out, source, previous_rooms, viewer, keep_open):
        self.bridge, self.out, self.source = bridge, out, source
        self.mapper = RoomMapper(previous_rooms)
        self.want_viewer, self.keep_open = viewer, keep_open
        self.viewer = None
        self.base_position = None
        self.previous_camera_target = None
        self.stopping = False
        self.report = {"source_map": str(source) if source else None, "output": str(out)}
        self.controller = None

    def stop(self, signum, frame):
        self.stopping = True

    def running(self):
        return (
            not self.stopping
            and self.bridge.ok()
            and (self.viewer is None or self.viewer.is_running())
        )

    def close_viewer(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def sync_viewer(self):
        if self.viewer is None:
            return
        # Follow the robot in the spectator view while preserving manual pan,
        # zoom and orbit. Physics can advance many steps between rendered frames.
        target = self.base_position.copy()
        with self.viewer.lock():
            self.viewer.cam.lookat[:] += target - self.previous_camera_target
        self.previous_camera_target = target
        self.viewer.sync()

    def start(self, sim, controller, perception):
        self.controller = controller
        if self.want_viewer:
            self.viewer = open_apartment_viewer(sim.model, sim.data)
            self.base_position = sim.data.body("base_link").xpos
            self.previous_camera_target = self.base_position.copy()
        self.report.update(
            initial_known_cells=int((controller.grid >= 0).sum()),
            initial_surface_voxels=len(perception.cloud.voxels),
            initial_tracks=len(perception.memory.tracks),
            initial_inspected_floor_cells=len(controller._viewed_floor),
            device=str(perception.models.device),
            status="exploring",
        )
        write_json(self.out / "live-run.json", self.report)
        if self.source:
            self.bridge.event(
                f"Loaded {self.source} with {self.report['initial_known_cells']} mapped cells "
                f"and {self.report['initial_tracks']} prior object and surface tracks. "
                "Stretch is starting at the calibrated map origin."
            )
            self.bridge.prior(perception)
        else:
            self.bridge.event(
                "Stretch is starting with an empty map. Exploring reachable frontiers."
            )
        self.bridge.navigation(controller, [], force=True)
        rooms = self.update_rooms(perception)
        if self.source:
            for r in rooms:
                if r["label"] != "unknown":
                    self.bridge.event(
                        f"Prior map: Region {r['id']} is likely the {r['label']}. {r['reason']}"
                    )

    def update_rooms(self, perception):
        c = self.controller
        snapshot = self.mapper.update(c.grid, c.origin, c.resolution, perception.memory.tracks)
        self.bridge.rooms(snapshot)
        write_json(self.out / "rooms.json", {"frame": "map", "rooms": snapshot["rooms"]})
        return snapshot["rooms"]

    def view(self, view, rgb, perception):
        self.bridge.observation(view, rgb, perception)
        if len(perception.frames) % 3 == 0:
            self.update_rooms(perception)
        self.sync_viewer()

    def tick(self, controller, path, perception, step):
        self.bridge.navigation(controller, path)
        if step and step % 18 == 0:
            self.update_rooms(perception)
        self.sync_viewer()

    def finish(self, controller, path, perception, status):
        rooms = self.update_rooms(perception)
        self.bridge.navigation(controller, path, force=True)
        np.savez_compressed(
            self.out / "slam-surfaces.npz",
            surfaces=np.asarray(list(controller._surfaces.values())).reshape(-1, 4),
        )
        save_survey_state(controller, self.out)
        save_surface_votes(perception.cloud, self.out)
        labels = {r["id"]: r["label"] for r in rooms}
        items = []
        for track in perception.memory.tracks:
            if track["source"] == "household-yolov8n":
                rid = self.mapper.region_at(track["position_m"])
                items.append(
                    dict(
                        label=track["label"],
                        position_m=track["position_m"],
                        region_id=rid,
                        room=labels.get(rid, "unknown"),
                        supporting_views=len(track["views"]),
                    )
                )
        write_json(
            self.out / "rooms.json", dict(frame="map", rooms=rooms, household_item_candidates=items)
        )
        handoff = self.out / "step4-input.json"
        data = json.loads(handoff.read_text())
        data.update(inferred_rooms="rooms.json", event_history="events.jsonl")
        write_json(handoff, data)
        self.report.update(
            status=status,
            final_known_cells=int((controller.grid >= 0).sum()),
            final_surface_voxels=len(perception.cloud.voxels),
            new_rgbd_views=len(perception.frames),
            rooms=[r["label"] for r in rooms],
            scan_matching=controller.stats(),
        )
        write_json(self.out / "live-run.json", self.report)
        self.bridge.event(
            f"Survey {status}. Saved the map, room evidence, and cloud to {self.out}."
        )
        if self.keep_open and self.running():
            self.bridge.event(
                "Final map ready to inspect. Close MuJoCo or press Ctrl-C in the launch terminal to exit."
            )
            while self.running():
                if self.viewer is not None:
                    self.viewer.sync()
                self.bridge.spin_once(0.08)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=["course", "original", "rearranged"], default="course")
    parser.add_argument("--map", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--keep-open", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.max_steps < 0:
        parser.error("--max-steps must be nonnegative")
    os.environ.setdefault("MUJOCO_GL", "glfw" if args.viewer else "egl")
    from .live_ros import LiveRos
    from .preprocess import explore, Perception

    controller, source, companion = (
        read_map(args.map, args.layout) if args.map else (None, None, False)
    )
    if source:
        seed_scan_matcher(controller, source, companion)
    project = Path(__file__).resolve().parents[1]
    out = (
        (args.out or project / "runs" / datetime.now().strftime("live-%Y%m%d-%H%M%S-%f"))
        .expanduser()
        .resolve()
    )
    out.mkdir(parents=True, exist_ok=False)
    print(f"PLINY survey output: {out}", flush=True)
    bridge = LiveRos(out)
    try:
        perception = Perception(args.device, out)
        previous = None
        if companion:
            restore_semantics(perception, source.parent)
            old_rooms = source.with_name("rooms.json")
            if old_rooms.is_file():
                previous = json.loads(old_rooms.read_text())
        live = LiveSurvey(bridge, out, source, previous, args.viewer, args.keep_open)
        signal.signal(signal.SIGINT, live.stop)
        signal.signal(signal.SIGTERM, live.stop)
        explore(out, args.layout, args.max_steps, perception, live=live, controller=controller)
        return 0 if live.report["status"] in ("finished", "step_limit", "stopped") else 1
    finally:
        bridge.close()


if __name__ == "__main__":
    raise SystemExit(main())
