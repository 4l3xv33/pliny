"""Locate the PLINY checkout for the ROS launcher."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument


def project_argument():
    share = Path(get_package_share_directory("pliny"))
    return DeclareLaunchArgument(
        "project", default_value=(share / "project-root.txt").read_text().strip(),
        description="PLINY checkout with the project code and local models",
    )
