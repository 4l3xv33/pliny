"""Explore a MuJoCo scene into a saved map or use a map for household commands."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration

from pliny_launch import project_argument
from pliny_launch.export_map import check_destination, export_map, scene_for_map


USAGE = """Usage:
  ros2 launch pliny pliny.launch.py mode:=explore xml:=/path/to/house.xml map:=/path/to/new-map
  ros2 launch pliny pliny.launch.py mode:=command map:=/path/to/saved-map [voice:=false]"""


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    mode = arg("mode")
    if mode not in ("explore", "command"):
        raise RuntimeError(f"Choose mode:=explore or mode:=command.\n{USAGE}")
    if not arg("map") or (mode == "explore" and not arg("xml")):
        raise RuntimeError(f"Missing required path for {mode} mode.\n{USAGE}")
    if mode == "command" and arg("xml"):
        raise RuntimeError(f"Command mode reads its scene from the saved map.\n{USAGE}")

    folder = Path(arg("map")).expanduser()
    if mode == "explore":
        xml = Path(arg("xml")).expanduser().resolve(strict=True)
        if not xml.is_file():
            raise ValueError(f"Expected a MuJoCo scene XML file: {xml}")
        folder = check_destination(folder)
        if int(arg("explore_max_steps")) < 0:
            raise ValueError("explore_max_steps must be nonnegative.")
    else:
        folder = folder.resolve()
        if folder.is_file() and folder.name == "map.yaml":
            folder = folder.parent
        xml = scene_for_map(folder)

    project = Path(arg("project")).expanduser().resolve()
    share = Path(get_package_share_directory("pliny"))
    viewer = arg("viewer") == "true"
    child_env = {"PLINY_SCENE_XML": str(xml)}
    if viewer and os.environ.get("DISPLAY"):
        child_env["PYGLFW_LIBRARY_VARIANT"] = os.environ.get("PYGLFW_LIBRARY_VARIANT", "x11")
    use_panel = mode == "command" and arg("voice") == "false"
    input_topic = f"/pliny/input/session_{uuid4().hex}" if use_panel else ""
    workspace = TemporaryDirectory(prefix=f"pliny-{mode}-")
    scratch = Path(workspace.name)
    actions = []

    def process(name, command, *, callback=None, env=None):
        proc = ExecuteProcess(name=name, cmd=command, cwd=str(project), output="screen",
                              additional_env={**child_env, **(env or {})})
        handler = OnProcessExit(target_action=proc, on_exit=callback or finished)
        actions.extend([RegisterEventHandler(handler), proc])

    def finished(event, ctx):
        if ctx.is_shutdown:
            return
        if event.returncode:
            raise RuntimeError(f"{event.process_name} exited with code {event.returncode}")
        return [EmitEvent(event=Shutdown(reason=f"{event.process_name} closed"))]

    def main_finished(event, ctx):
        # Only the main child writes the temporary workspace. Wait for its exit
        # before cleanup, including when the user closes RViz or sends Ctrl-C.
        try:
            if mode == "explore" and not ctx.is_shutdown and event.returncode == 0:
                export_map(scratch / "survey", folder, xml=xml)
                return [LogInfo(msg=f"Exploration complete. Saved map to {folder}."),
                        EmitEvent(event=Shutdown(reason="Map saved"))]
            return finished(event, ctx)
        finally:
            workspace.cleanup()

    if arg("rviz") == "true":
        process("pliny_rviz", ["rviz2", "-d", str(share / "config/exploration.rviz")],
                env={"PLINY_RVIZ_INPUT": input_topic})
        if mode == "command":
            process("pliny_saved_survey", [sys.executable, "-u", "-m", "pliny.survey_display",
                                           str(folder), "--map-only"])

    if mode == "explore":
        actions.append(LogInfo(msg=f"Exploring {xml} from an empty map. Destination: {folder}"))
        process("pliny_exploration", [str(project / ".venv-vision/bin/python"), "-u", "-m",
                "pliny.live_explore", "--layout", "course", "--out", str(scratch / "survey"),
                "--max-steps", arg("explore_max_steps"), "--no-keep-open",
                "--viewer" if viewer else "--no-viewer"], callback=main_finished)
    else:
        cmd = [sys.executable, "-u", "-m", "pliny.voice", "--execution", "course",
               "--course-map", str(folder), "--out", str(scratch)]
        if use_panel:
            cmd.extend(["--rviz-input", input_topic])
        else:
            cmd.extend(["--speaker", arg("speaker")])
            if arg("recordings"):
                cmd.extend(["--recordings", str(Path(arg("recordings")).expanduser().resolve())])
        if arg("server"):
            cmd.extend(["--server", arg("server")])
        if viewer:
            cmd.append("--viewer")
        actions.append(LogInfo(msg=f"Using scene {xml} and saved map {folder}."))
        process("pliny_voice", cmd, callback=main_finished)
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="", description="Required: explore or command."),
        DeclareLaunchArgument("map", default_value="", description="Required: new/empty destination in explore mode, saved survey folder or map.yaml in command mode."),
        DeclareLaunchArgument("xml", default_value="", description="Required in explore mode: path to a Stretch-compatible MuJoCo scene XML."),
        DeclareLaunchArgument("voice", default_value="true", choices=["true", "false"],
                              description="In command mode, use the Atom or set false to type in RViz."),
        DeclareLaunchArgument("viewer", default_value="true", choices=["true", "false"],
                              description="Open the MuJoCo viewer."),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"],
                              description="Open RViz for exploration or command input."),
        DeclareLaunchArgument("explore_max_steps", default_value="2500",
                              description="Maximum exploration steps. A partial survey is discarded."),
        DeclareLaunchArgument("recordings", default_value="",
                              description="Optional external inbox of Atom push-to-talk WAV files."),
        DeclareLaunchArgument("speaker", default_value="atom", choices=["atom", "laptop"]),
        DeclareLaunchArgument("server", default_value="",
                              description="Optional existing loopback llama.cpp server for commands."),
        project_argument(),
        OpaqueFunction(function=start),
    ])
