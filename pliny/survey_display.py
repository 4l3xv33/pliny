"""Display the saved survey used for voice planning in RViz until launch exits."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from rclpy.executors import ExternalShutdownException

from .live_ros import LiveRos, occupancy_message
from .saved_map import read_map, restore_semantics
from .semantic_map import SemanticMap
from .surface_cloud import SurfaceCloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("--map-only", action="store_true", help="The running simulator publishes the robot pose and path")
    args = parser.parse_args()
    folder = args.survey
    info = folder / "exploration.json"
    layout = json.loads(info.read_text())["layout"] if info.is_file() else ""
    grid, _, _ = read_map(folder, layout)
    scene = SimpleNamespace(memory=SemanticMap(), cloud=SurfaceCloud())
    restore_semantics(scene, folder)
    ros = LiveRos(out=None, node_name="pliny_saved_survey")
    try:
        # The restored simulator starts at the calibrated map origin. No route
        # has been driven this session. Use the normal exploration markers.
        if args.map_only:
            # These movable objects now have live simulator body markers.
            scene.memory.tracks = [t for t in scene.memory.tracks
                                   if t["label"].replace("_", " ").replace("-", " ").lower()
                                   not in {"water bottle", "jam jar", "milk container"}]
            stamp = ros.node.get_clock().now().to_msg()
            ros.map_pub.publish(occupancy_message(grid.grid, grid.origin, grid.resolution, stamp))
        else:
            ros.navigation(grid, [], force=True)
        ros.prior(scene)
        rooms = folder / "rooms.json"
        if rooms.is_file():
            ros.rooms({"events": [], "rooms": json.loads(rooms.read_text())["rooms"]})
        ros.node.get_logger().info(f"Displaying saved survey from {folder}")
        while ros.ok():
            ros.spin_once(0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        ros.close()


if __name__ == "__main__":
    main()
