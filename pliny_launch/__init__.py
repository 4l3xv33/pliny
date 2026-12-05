"""Launch the course project's Python entry points with their installed dependencies."""

from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration


def project_argument():
    share = Path(get_package_share_directory("pliny"))
    return DeclareLaunchArgument(
        "project", default_value=(share / "project-root.txt").read_text().strip(),
        description="PLINY checkout with the project code and local models",
    )


def run_pliny(context, module, args, name):
    project = Path(LaunchConfiguration("project").perform(context)).expanduser().resolve()
    # Request planning and the fixture simulator both use the laptop's course Python.
    # The separate exploration launch uses the vision environment for torch.
    if not (project / "pliny" / "__main__.py").is_file():
        raise RuntimeError(f"PLINY checkout missing under {project}. Set project:=/path/to/pliny.")
    process = ExecuteProcess(
        cmd=[sys.executable, "-u", "-m", module, *args], cwd=str(project),
        name=name, output="screen",
    )

    def check_exit(event, launch_context):
        if event.returncode and not launch_context.is_shutdown:
            raise RuntimeError(f"{name} exited with code {event.returncode}. See the process output above.")

    return [RegisterEventHandler(OnProcessExit(target_action=process, on_exit=check_exit)), process]
