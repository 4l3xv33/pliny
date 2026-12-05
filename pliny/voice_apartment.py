"""Show the furnished survey apartment at the calibrated start of a voice session."""
import argparse
from contextlib import closing
import os
import signal
from threading import Event


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("original", "rearranged"), default="rearranged")
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "glfw")
    from .apartment_viewer import open_apartment_viewer
    from .explore_sim import ExploreSim

    stop = Event()

    def shutdown(signum, frame):
        stop.set()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    with closing(ExploreSim(args.layout)) as apartment, open_apartment_viewer(
        apartment.model, apartment.data
    ) as viewer:
        print(f"Opened the {args.layout} apartment at its starting pose.", flush=True)
        while viewer.is_running() and not stop.wait(0.1):
            viewer.sync()


if __name__ == "__main__":
    main()
