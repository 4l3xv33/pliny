"""Run with `python3 -m pliny "Bring the jam jar to the living room"`."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from .pipeline import run_request, write_json


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["translate"]:
        from .translate import main as translate
        return translate(argv[1:])
    parser = argparse.ArgumentParser(
        description="Plan and execute a household task with simulated Stretch.",
        epilog='For local language-model planning, use python3 -m pliny translate "YOUR REQUEST".',
    )
    parser.add_argument("command", help="Typed substitute for a confirmed voice request")
    parser.add_argument("--scene", choices=["auto", "course", "house", "drawer", "sink", "cabinet"], default="auto",
                        help="Stock course house by default; relocation options select the house test fixture")
    parser.add_argument("--drawer-start", choices=["closed", "open"], default="closed",
                        help="Initial state of the isolated simulated drawer")
    parser.add_argument("--cabinet-start", choices=["closed", "open"], default="closed",
                        help="Initial state of the hinged cabinet door")
    parser.add_argument("--plan-only", action="store_true", help="Emit the generated PDDL and plan")
    parser.add_argument("--world", metavar="JSON", type=Path, help="Use a saved semantic world with --plan-only")
    parser.add_argument("--jar-offset", type=float, nargs=2, metavar=("DX", "DY"), default=(0., 0.),
                        help="Shift the jar in metres at simulator reset to test visual localization")
    parser.add_argument("--jar-start", choices=["pickup-counter", "kitchen-counter", "coffee-table", "nightstand", "sink", "cabinet"],
                        default="pickup-counter", help="Initial location of the jam jar at simulator reset")
    parser.add_argument("--out", metavar="NEW_DIR", type=Path, help="New directory for the plan and execution evidence")
    args = parser.parse_args(argv)
    relocate = tuple(args.jar_offset) != (0., 0.) or args.jar_start != "pickup-counter"
    if args.scene == "auto":
        args.scene = "house" if relocate else "course"
    if args.scene == "course" and relocate:
        parser.error("Use --scene house for a deliberately repositioned jar.")
    if args.world and not args.plan_only:
        parser.error("--world is a planner input. Use --plan-only for a saved scene.")
    if args.world and (tuple(args.jar_offset) != (0., 0.) or args.jar_start != "pickup-counter"):
        parser.error("Simulator startup options cannot be used with a saved world.")
    if args.scene == "drawer" and (args.world or args.plan_only or args.jar_start != "pickup-counter"
                                   or tuple(args.jar_offset) != (0., 0.)):
        parser.error("The drawer station accepts a physical command and optional --drawer-start.")
    if args.scene in {"sink", "cabinet"}:
        if args.world or args.plan_only or tuple(args.jar_offset) != (0., 0.):
            parser.error("The sink and cabinet stations execute physical commands at their fixture.")
        if args.jar_start not in {"pickup-counter", "kitchen-counter", args.scene}:
            parser.error(f"Choose a counter or {args.scene} for --jar-start in this scene.")
    elif args.jar_start in {"sink", "cabinet"}:
        parser.error(f"--jar-start {args.jar_start} requires --scene {args.jar_start}.")
    if args.scene != "cabinet" and args.cabinet_start != "closed":
        parser.error("--cabinet-start applies only to --scene cabinet.")
    if args.scene != "drawer" and args.drawer_start != "closed":
        parser.error("--drawer-start applies only to --scene drawer.")
    out = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    try:
        out.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.exit(2, f"Could not create a new run directory: {error}\n")
    backend = None
    try:
        print(f"Run directory: {out.resolve()}", flush=True)
        if args.scene in {"sink", "cabinet"}:
            start = args.scene if args.jar_start == args.scene else "counter"
            if args.scene == "sink":
                from .sink import run_sink_request
                report = run_sink_request(args.command, out, jar_start=start)
            else:
                from .cabinet_jar import run_cabinet_request
                report = run_cabinet_request(args.command, out, initial=args.cabinet_start, jar_start=start)
            print(report["status"].upper(), flush=True)
            return 0 if report["status"] == "verified" else 1
        if args.scene == "drawer":
            from .drawer import run_drawer_request
            report = run_drawer_request(args.command, out, initial=args.drawer_start)
            print(report["status"].upper(), flush=True)
            return 0
        if args.world or (args.scene == "course" and args.plan_only):
            from .translate import DEFAULT_COURSE_WORLD
            world = json.loads((args.world or DEFAULT_COURSE_WORLD).read_text(encoding="utf-8"))
        elif args.scene == "course":
            from .course_physics import CoursePhysics
            backend = CoursePhysics()
            world = backend.world
            write_json(out / "simulation.json", {
                "scene": str(backend.scene_path), "pose_source": "MuJoCo bodies and contacts",
                "initial_robot_at": world["robot_at"], "items": world["items"],
            })
        else:
            from .physics import KitchenPhysics
            backend = KitchenPhysics(jar_offset=args.jar_offset, jar_start=args.jar_start,
                                     on_event=lambda text: print(text, flush=True))
            write_json(out / "simulation.json", {
                "scene": str(backend.scene_path),
                "house_geometry": "static collision envelopes from sibling large_house.xml",
                "jar_start_fixture": args.jar_start, "jar_offset_m": args.jar_offset,
                "perception": "rendered Stretch RGB-D and ArUco 100",
                "pose_source": "MuJoCo base and camera poses",
                "navigation_map": "known collision geometry",
            })
            world = backend.world
            write_json(out / "discovery.json", backend.discovery)
            if not args.plan_only:
                backend.save_views(out, "discovery")
        report = run_request(args.command, world, out, backend=None if args.plan_only else backend,
                             on_event=lambda text: print(text, flush=True))
        if backend is not None and not args.plan_only:
            if args.scene == "house":
                report["final_views"] = backend.save_views(out, "final")
            if hasattr(backend, "mapper"):
                report["map"] = backend.mapper.save(out)
            write_json(out / "report.json", report)
        print(report["status"].upper(), flush=True)
        return 0
    except Exception as error:
        report_path = out / "report.json"
        details = json.loads(report_path.read_text()) if report_path.exists() else {"command": args.command}
        if backend is not None:
            if hasattr(backend, "discovery"):
                write_json(out / "discovery.json", backend.discovery)
            mapper = getattr(backend, "mapper", None)
            if mapper is not None and mapper.scans:
                try:
                    details["map"] = mapper.save(out)
                except (OSError, ValueError) as map_error:
                    details["map_error"] = str(map_error)
        details.update(status="failed", error=str(error))
        write_json(report_path, details)
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    sys.exit(main())
