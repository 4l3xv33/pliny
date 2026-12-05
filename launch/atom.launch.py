"""Run the Atom demo with a saved course map or survey the house before listening."""

import json
import os
from pathlib import Path
import sys
import tempfile
from uuid import uuid4

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration

from pliny_launch import project_argument


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    project = Path(arg("project")).expanduser().resolve()
    share = Path(get_package_share_directory("pliny"))
    if not (project / "pliny" / "voice.py").is_file():
        raise RuntimeError(f"Voice workflow missing under {project}. Check project:=PATH.")
    if arg("survey") and arg("world"):
        raise RuntimeError("Choose either survey:=DIR or world:=FILE.")
    execution = arg("execution")
    if execution == "auto":
        execution = "survey" if arg("survey") or arg("world") else "course"
    if execution == "course" and (arg("world") or arg("survey")):
        raise RuntimeError("The physical simulator supplies its own initial world. Omit survey and world.")
    fresh = arg("explore") == "true"
    if (fresh or arg("map")) and execution != "course":
        raise RuntimeError("explore and map apply to the course simulator.")
    if fresh and arg("map"):
        raise RuntimeError("Choose explore:=true for an empty map or map:=PATH for a saved map.")
    if int(arg("explore_max_steps")) < 0:
        raise RuntimeError("explore_max_steps must be nonnegative.")

    default_map = project / "maps" / "course-house"
    survey = default_map
    if arg("survey") or arg("map"):
        survey = Path(arg("survey") or arg("map")).expanduser().resolve()
        if arg("map") and survey.name == "map.yaml" and not survey.is_dir():
            survey = survey.parent
    manifest = survey / "exploration.json"
    if not fresh and (arg("survey") or arg("map")) and manifest.is_file():
        layout = json.loads(manifest.read_text()).get("layout")
        if layout and layout != "course":
            raise RuntimeError(f"Expected a large_house.xml course survey, got layout {layout!r}.")
    if arg("out"):
        output = Path(arg("out")).expanduser().resolve()
        if any(output.is_relative_to(folder.resolve()) for folder in (default_map, survey)):
            raise RuntimeError("Use an output directory separate from the saved map.")
    else:
        output = None
    if fresh:
        if output is None:
            runs = project / "runs"
            runs.mkdir(exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix="atom-explore-", dir=runs))
        else:
            output.mkdir(parents=True, exist_ok=False)
        survey = output / "survey"

    voice_enabled = arg("voice") == "true"
    # RViz can start before exploration. Both phases get the same session-specific input topic.
    input_topic = "" if voice_enabled else f"/pliny/input/session_{uuid4().hex}"
    voice_args = ["--execution", execution]
    if voice_enabled:
        voice_args.extend(["--speaker", arg("speaker")])
        if arg("recordings"):
            voice_args.extend(["--recordings", str(Path(arg("recordings")).expanduser().resolve())])
    else:
        voice_args.extend(["--rviz-input", input_topic])
    for name in ("survey", "world"):
        if arg(name):
            voice_args.extend(["--" + name, str(Path(arg(name)).expanduser().resolve())])
    if output:
        voice_args.extend(["--out", str(output)])
    if execution == "course":
        voice_args.extend(["--course-map", str(survey)])
    if fresh:
        voice_args.extend(["--resume-exploration", str(survey)])
    if arg("server"):
        voice_args.extend(["--server", arg("server")])
    viewer = arg("viewer") == "true"
    if execution == "course" and viewer:
        voice_args.append("--viewer")
    window_env = {}
    if viewer and os.environ.get("DISPLAY"):
        window_env["PYGLFW_LIBRARY_VARIANT"] = os.environ.get("PYGLFW_LIBRARY_VARIANT", "x11")

    def process(name, command, extra_env=None):
        return ExecuteProcess(cmd=command, cwd=str(project), name=name, output="screen",
                              additional_env={**window_env, **(extra_env or {})})

    def finished(event, ctx):
        if ctx.is_shutdown:
            return
        if event.returncode:
            raise RuntimeError(f"{event.process_name} exited with code {event.returncode}")
        return [EmitEvent(event=Shutdown(reason=f"{event.process_name} closed"))]

    def watch(action, callback=finished):
        return [RegisterEventHandler(OnProcessExit(target_action=action, on_exit=callback)), action]

    use_survey = execution == "survey" and not arg("world")
    show_map = fresh or ((use_survey or execution == "course") and (survey / "map.yaml").is_file())
    if execution == "course" and not show_map:
        raise RuntimeError(f"Course map.yaml missing from {survey}")
    actions = []
    if arg("rviz") == "true":
        config = "exploration.rviz" if show_map else "voice.rviz"
        rviz = process("pliny_rviz", ["rviz2", "-d", str(share / "config" / config)],
                       {"PLINY_RVIZ_INPUT": input_topic,
                        "PLINY_EXPORT_SOURCE": str(survey) if fresh else "",
                        "PLINY_DEFAULT_MAP_DIR": str(default_map)})
        actions.extend(watch(rviz))

    def start_voice():
        phase = []
        if show_map and arg("rviz") == "true":
            command = [sys.executable, "-u", "-m", "pliny.survey_display", str(survey)]
            if execution == "course":
                command.append("--map-only")
            phase.extend(watch(process("pliny_saved_survey", command)))
        phase.extend(watch(process("pliny_voice", [sys.executable, "-u", "-m", "pliny.voice", *voice_args])))
        return phase

    if not fresh:
        return actions + start_voice()

    def survey_finished(event, ctx):
        if ctx.is_shutdown:
            return
        report = survey / "live-run.json"
        status = json.loads(report.read_text()).get("status") if report.is_file() else "no final report"
        if event.returncode or status != "finished":
            raise RuntimeError(f"Exploration ended with status {status} (exit {event.returncode}). "
                               f"Command input was not started. Survey output: {survey}")
        for name in ("map.yaml", "course-state.npz"):
            artifact = survey / name
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise RuntimeError(f"Completed exploration is missing {artifact}. Command input was not started.")
        return [LogInfo(msg=f"Exploration finished. Starting command input with {survey}."), *start_voice()]

    explore = process("pliny_exploration", [str(project / ".venv-vision/bin/python"), "-u", "-m",
                      "pliny.live_explore", "--layout", "course", "--out", str(survey),
                      "--max-steps", arg("explore_max_steps"), "--no-keep-open",
                      "--viewer" if viewer else "--no-viewer"])
    return [*actions, LogInfo(msg=f"Exploring from scratch. This run's map: {survey}"), *watch(explore, survey_finished)]



def generate_launch_description():
    return LaunchDescription([
        project_argument(),
        DeclareLaunchArgument("voice", default_value="true", choices=["true", "false"],
                              description="Use Atom push-to-talk. Set false to type and confirm commands in RViz."),
        DeclareLaunchArgument("explore", default_value="false", choices=["true", "false"],
                              description="Explore from an empty map before accepting commands"),
        DeclareLaunchArgument("map", default_value="",
                              description="Saved course survey folder or its map.yaml (default: maps/course-house/map.yaml)"),
        DeclareLaunchArgument("explore_max_steps", default_value="2500",
                              description="Safety limit for live exploration. Reaching it stops the run before voice mode."),
        DeclareLaunchArgument("recordings", default_value="",
                              description="Folder receiving new push-to-talk WAVs (default: ~/Music/PLINY recordings)"),
        DeclareLaunchArgument("speaker", default_value="atom", choices=["atom", "laptop"]),
        DeclareLaunchArgument("execution", default_value="auto", choices=["auto", "course", "survey"],
                              description="Default: instructor large_house.xml with physical execution. Explicit survey and world inputs use symbolic execution"),
        DeclareLaunchArgument("survey", default_value="", description="Saved survey directory"),
        DeclareLaunchArgument("world", default_value="", description="Alternative symbolic world JSON"),
        DeclareLaunchArgument("server", default_value="", description="Optional existing loopback llama.cpp server"),
        DeclareLaunchArgument("out", default_value="", description="Directory for the voice session's artifacts"),
        DeclareLaunchArgument("viewer", default_value="true", choices=["true", "false"],
                              description="Open the MuJoCo viewer for the selected surveyed layout or physical house"),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        OpaqueFunction(function=start),
    ])
