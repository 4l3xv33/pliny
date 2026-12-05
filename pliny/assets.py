"""Resolve instructor-exported MJCF asset references against this installation."""

from importlib.util import find_spec
from pathlib import Path


def resolve_scene_assets(root, scene_path):
    """Convert relative MJCF asset paths to the installed course/package paths in memory."""
    for element in root.iter():
        for attr in ("file", "assetdir"):
            asset = element.get(attr)
            if asset is None:
                continue
            package, _, relative = asset.partition("/")
            if package in {"stretch_mujoco", "robocasa", "robosuite"}:
                spec = find_spec(package)
                if spec is None or spec.origin is None:
                    raise FileNotFoundError(f"Missing course asset package: {package}")
                path = Path(spec.origin).parent / relative
            else:
                path = Path(scene_path).parent / asset
            element.set(attr, str(path))
