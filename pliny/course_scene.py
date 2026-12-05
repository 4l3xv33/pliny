"""Load the furnished instructor MJCF with the standard large_house launch pose."""

import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

from .assets import resolve_scene_assets


def course_xml():
    course = Path(os.environ.get("CS685_MATERIALS", Path.home() / "ament_ws/src/cs685_fall26_materials"))
    return course / "casas/large_house/large_house.xml"


def load_course_scene():
    """Return a live model and state for the full installed CS 685 apartment."""
    source = course_xml()
    root = ET.parse(source).getroot()
    resolve_scene_assets(root, source)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    # Match large_house_mujoco_driver's default kitchen spawn, retaining base roll and pitch.
    base_joint = model.body("base_link").jntadr[0]
    base_q = model.jnt_qposadr[base_joint]
    data.qpos[base_q:base_q + 2] = (3.04, -3.0)
    rotation = data.qpos[base_q + 3:base_q + 7]
    w, x, y, z = rotation
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    angle = (math.pi / 2 - yaw) / 2
    c, s = math.cos(angle), math.sin(angle)
    rotation[:] = (c*w - s*z, c*x - s*y, c*y + s*x, c*z + s*w)
    data.ctrl[:] = model.keyframe("home").ctrl
    mujoco.mj_forward(model, data)
    return model, data
