"""Export a completed live course survey selected in the RViz panel."""

import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import yaml


MAP_FILES = (
    "map.yaml", "map.pgm", "rooms.json", "semantic-map.json", "semantic-surfaces.ply",
    "survey-state.npz", "slam-surfaces.npz", "surface-votes.npz", "exploration.json",
    "live-run.json",
)


def check_source(source):
    for name in MAP_FILES:
        path = source / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"The survey is missing {name}.")
    run = json.loads((source / "live-run.json").read_text())
    exploration = json.loads((source / "exploration.json").read_text())
    if (run.get("status") != "finished" or exploration.get("status") != "finished"
            or exploration.get("layout") != "course"):
        raise ValueError("Export requires a completed course exploration.")
    metadata = yaml.safe_load((source / "map.yaml").read_text())
    if (not isinstance(metadata, dict) or metadata.get("image") != "map.pgm"
            or metadata.get("mode") != "trinary"):
        raise ValueError("Expected a trinary course map with a local map.pgm image.")


def exchange_directories(staged, target):
    # Linux renameat2 publishes the entire map with a single filesystem operation.
    # On error the previous map still occupies its original path.
    libc = ctypes.CDLL(None, use_errno=True)
    exchange = libc.renameat2
    exchange.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    exchange.restype = ctypes.c_int
    at_fdcwd, rename_exchange = -100, 2
    if exchange(at_fdcwd, os.fsencode(staged), at_fdcwd, os.fsencode(target), rename_exchange):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)


def export_map(source, target, *, replace=False):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Choose an export directory separate from the running survey.")
    check_source(source)
    # Exports to the same parent serialize, including creation of a new map.
    parent_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(parent_fd, fcntl.LOCK_EX)
        if target.exists():
            if not target.is_dir():
                raise ValueError("Choose a directory to hold the map bundle.")
            if any(target.iterdir()):
                manifest = target / "exploration.json"
                if (not (target / "map.yaml").is_file() or not manifest.is_file()
                        or json.loads(manifest.read_text()).get("layout") != "course"):
                    raise ValueError("Choose an empty directory or an existing PLINY course map.")
            if (target / "map.yaml").exists() and not replace:
                raise ValueError("Replacing the existing map requires confirmation.")
        with TemporaryDirectory(prefix=".pliny-export-", dir=target.parent) as temporary:
            staged = Path(temporary) / "map"
            staged.mkdir()
            for name in MAP_FILES:
                shutil.copy2(source / name, staged / name)
            if target.exists():
                # Keep notes and other user files. They stay on the same filesystem
                # and retain their contents and metadata during the directory exchange.
                for path in target.iterdir():
                    if path.name in MAP_FILES:
                        continue
                    if path.is_dir() and not path.is_symlink():
                        shutil.copytree(path, staged / path.name, copy_function=os.link, symlinks=True)
                    else:
                        os.link(path, staged / path.name, follow_symlinks=False)
                shutil.copystat(target, staged)
                exchange_directories(staged, target)
            else:
                staged.rename(target)
    finally:
        os.close(parent_fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    try:
        export_map(args.source, args.target, replace=args.replace)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
