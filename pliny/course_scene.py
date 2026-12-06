"""Load the selected Stretch MJCF, including the CS 685 asset package references."""

import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

from .assets import resolve_scene_assets


def default_course_xml():
    course = Path(os.environ.get("CS685_MATERIALS", Path.home() / "ament_ws/src/cs685_fall26_materials"))
    return (course / "casas/large_house/large_house.xml").expanduser().resolve()


def course_xml():
    selected = os.environ.get("PLINY_SCENE_XML")
    return Path(selected).expanduser().resolve() if selected else default_course_xml()


def load_course_scene():
    """Load the XML and its authored spawn, applying the course driver's stock spawn when applicable."""
    source = course_xml()
    root = ET.parse(source).getroot()
    uses_course_assets = any(
        element.get(attr, "").startswith(("stretch_mujoco/", "robosuite/", "robocasa/"))
        for element in root.iter() for attr in ("file", "assetdir")
    )
    if uses_course_assets:
        resolve_scene_assets(root, source)
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    else:
        # Let MuJoCo resolve includes, compiler directories and assets relative to this XML.
        model = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(model)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    joint = model.body_jntadr[base_id] if base_id >= 0 else -1
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"{source} must contain a Stretch base_link with a free joint.")
    stock = default_course_xml()
    if source == stock or (stock.is_file() and source.read_bytes() == stock.read_bytes()):
        # Match large_house_mujoco_driver's kitchen spawn, retaining base roll and pitch.
        base_q = model.jnt_qposadr[joint]
        data.qpos[base_q:base_q + 2] = (3.04, -3.0)
        rotation = data.qpos[base_q + 3:base_q + 7]
        w, x, y, z = rotation
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        angle = (math.pi / 2 - yaw) / 2
        c, s = math.cos(angle), math.sin(angle)
        rotation[:] = (c*w - s*z, c*x - s*y, c*y + s*x, c*z + s*w)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home >= 0:
        data.ctrl[:] = model.key_ctrl[home]
    mujoco.mj_forward(model, data)
    return model, data
