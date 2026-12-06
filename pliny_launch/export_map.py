"""Publish a finished survey as a reusable map, separate from session diagnostics."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import yaml


MEASUREMENTS = ("map.yaml", "map.pgm", "rooms.json", "semantic-surfaces.ply", "surface-votes.npz")
MAP_FILES = (*MEASUREMENTS, "semantic-map.json", "exploration.json")
COURSE_XML = Path("casas/large_house/large_house.xml")


def _materials():
    root = os.environ.get("CS685_MATERIALS", Path.home() / "ament_ws/src/cs685_fall26_materials")
    return Path(root).expanduser().resolve()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _scene_reference(xml, folder):
    xml = Path(xml).expanduser().resolve(strict=True)
    if not xml.is_file():
        raise ValueError(f"Expected a MuJoCo XML file: {xml}")
    materials = _materials()
    if xml.is_relative_to(materials):
        base, relative = "course-materials", xml.relative_to(materials)
    else:
        base, relative = "map", os.path.relpath(xml, folder)
    return {"base": base, "path": str(relative), "sha256": hashlib.sha256(xml.read_bytes()).hexdigest()}


def scene_for_map(folder):
    """Resolve the matching scene after relocation and reject changed XML before launch."""
    folder = Path(folder).expanduser().resolve()
    if not (folder / "map.yaml").is_file() or not (folder / "exploration.json").is_file():
        raise ValueError(f"Expected a saved PLINY map folder with map.yaml and exploration.json: {folder}")
    metadata = _read(folder / "exploration.json")
    if metadata.get("layout") != "course":
        raise ValueError(f"Expected a PLINY course-format survey in {folder}.")
    scene = metadata.get("scene")
    if scene is None and metadata.get("status") == "finished":
        # Older course exports always used this single instructor scene.
        xml = _materials() / COURSE_XML
        digest = metadata.get("source_sha256")
    else:
        if not isinstance(scene, dict) or scene.get("base") not in ("course-materials", "map"):
            raise ValueError(f"The saved map in {folder} does not identify its scene.")
        relative = scene.get("path")
        digest = scene.get("sha256")
        if (not isinstance(relative, str) or not relative or Path(relative).is_absolute()
                or not isinstance(digest, str) or len(digest) != 64):
            raise ValueError(f"Invalid scene reference in {folder / 'exploration.json'}.")
        base = _materials() if scene["base"] == "course-materials" else folder
        xml = (base / relative).resolve()
    if not xml.is_file():
        raise ValueError(f"Saved map scene XML was not found at {xml} (map: {folder}).")
    if digest is not None and hashlib.sha256(xml.read_bytes()).hexdigest() != digest:
        raise ValueError(f"The scene XML at {xml} differs from the scene used to create {folder}.")
    return xml


def check_destination(target):
    """Allow only an absent or empty destination directory."""
    target = Path(target).expanduser()
    if target.is_symlink():
        raise ValueError(f"Map output must be a directory, not a symbolic link: {target}")
    target = target.resolve()
    ancestor = next(parent for parent in (target, *target.parents) if parent.exists())
    if not ancestor.is_dir():
        raise ValueError(f"The map output path must be a directory: {ancestor}")
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Map output must be a new or empty directory: {target}")
    return target


def check_source(source):
    for name in (*MAP_FILES, "live-run.json"):
        file = source / name
        if not file.is_file() or file.stat().st_size == 0:
            raise ValueError(f"The survey is missing {name}.")
    run = _read(source / "live-run.json")
    info = _read(source / "exploration.json")
    if run.get("status") != "finished" or info.get("status") != "finished" or info.get("layout") != "course":
        raise ValueError("Export requires a completed live exploration.")
    origin = info.get("map_origin_world")
    if not isinstance(origin, list) or len(origin) != 3 or not all(math.isfinite(v) for v in origin):
        raise ValueError("The survey is missing its map-to-world transform.")
    metadata = yaml.safe_load((source / "map.yaml").read_text())
    if not isinstance(metadata, dict) or metadata.get("image") != "map.pgm" or metadata.get("mode") != "trinary":
        raise ValueError("Expected a trinary occupancy map with a local map.pgm image.")
    return origin


def _mapped_observations(semantic):
    # Keep the measured geometry that supports object placement, without the
    # original frame timing, image boxes or raw per-frame detector output.
    tracks = semantic["tracks"]
    for frame in semantic.get("frames", []):
        for observation in frame["predictions"]:
            if "track" in observation and "sample_bounds_m" in observation:
                track = tracks[observation["track"]]
                track.setdefault("sample_bounds_m", []).append(observation["sample_bounds_m"])
    return {"coordinate_frame": semantic["coordinate_frame"],
            "segment_classes": semantic["models"]["segment_classes"], "tracks": tracks}


def export_map(source, target, *, xml):
    source = Path(source).resolve()
    target = check_destination(target)
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Choose a map output separate from the running survey.")
    origin = check_source(source)
    scene = _scene_reference(xml, target)
    checkpoint = source / "course-state.npz"
    if checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as state:
            signature = json.loads(str(state["signature"]))
        if signature["course_sha256"] != scene["sha256"]:
            raise ValueError("The supplied XML differs from the XML used in this survey.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pliny-export-", dir=target.parent) as temp:
        staged = Path(temp) / "map"
        staged.mkdir()
        for name in MEASUREMENTS:
            shutil.copy2(source / name, staged / name)
        _write(staged / "semantic-map.json", _mapped_observations(_read(source / "semantic-map.json")))
        _write(staged / "exploration.json", {"layout": "course", "map_origin_world": origin, "scene": scene})
        # POSIX directory rename atomically publishes a complete map and refuses
        # a nonempty destination, including one populated by a competing export.
        staged.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--xml", required=True, type=Path)
    args = parser.parse_args()
    try:
        export_map(args.source, args.target, xml=args.xml)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
