"""Ground a small spoken-command grammar into a typed STRIPS planning problem."""

import copy
import re
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path


DOMAIN_PATH = Path(__file__).with_name("domain.pddl")
IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]*")


class PlanningError(ValueError):
    """The observed world, requested goal or proposed action is invalid."""


def validate_world(world):
    """Validate fields used by the planner; adapters can add sensor-specific metadata."""
    if not isinstance(world, dict):
        raise PlanningError("The world must be a JSON object.")
    for group in ("rooms", "stations", "items"):
        entries = world.get(group)
        if not isinstance(entries, dict):
            raise PlanningError(f"Expected a mapping of {group}.")
        for name, data in entries.items():
            if not isinstance(name, str) or not IDENTIFIER.fullmatch(name):
                raise PlanningError(f"Invalid PDDL identifier in {group}: {name!r}")
            if not isinstance(data, dict):
                raise PlanningError(f"Expected an object describing {name!r}.")
            aliases = data.get("aliases", [])
            if not isinstance(aliases, list) or any(not isinstance(a, str) or not a.strip() for a in aliases):
                raise PlanningError(f"Aliases for {name!r} must be a list of nonempty strings.")
    rooms, stations, items = world["rooms"], world["stations"], world["items"]
    if set(stations) & set(items):
        raise PlanningError("An item and a station must have distinct PDDL identifiers.")
    if world.get("robot_at") not in stations:
        raise PlanningError("The robot needs a known starting station.")
    for name, station in stations.items():
        if station.get("kind") not in {"surface", "container", "waypoint", "pickup"} or station.get("room") not in rooms:
            raise PlanningError(f"Station {name!r} needs a known room and a valid kind.")
        if station["kind"] == "container" and not isinstance(station.get("open"), bool):
            raise PlanningError(f"Container {name!r} needs an observed true/false open state.")
        if station.get("always_open") and (station["kind"] != "container" or not station["open"]):
            raise PlanningError(f"Always-open station {name!r} must be an open container.")
    for name, room in rooms.items():
        target = room.get("delivery_surface")
        if target is not None and (target not in stations or stations[target]["kind"] != "surface"
                                   or stations[target]["room"] != name):
            raise PlanningError(f"Room {name!r} must designate a surface in that room.")
    held = world.get("holding")
    if held is not None and held not in items:
        raise PlanningError(f"Unknown held item {held!r}.")
    for name, item in items.items():
        location = item.get("at")
        if name == held:
            if location is not None:
                raise PlanningError(f"Held item {name!r} cannot also be at a station.")
        elif location not in stations or stations[location]["kind"] == "waypoint":
            raise PlanningError(f"Item {name!r} needs an observed pickup location, surface or container.")
    edges = world.get("connections")
    if not isinstance(edges, list):
        raise PlanningError("Expected a list of undirected station connections.")
    for edge in edges:
        if (not isinstance(edge, (tuple, list)) or len(edge) != 2
                or any(s not in stations for s in edge) or edge[0] == edge[1]):
            raise PlanningError(f"Invalid station connection {edge!r}.")


def _words(name):
    return " ".join(name.lower().replace("-", " ").replace("_", " ").split())


def _matches(phrase, entries):
    text = re.sub(r"^(the|a|an) ", "", _words(phrase))
    return [key for key, data in entries.items()
            if text in {_words(n) for n in [key, *data.get("aliases", [])]}]


def _one(phrase, matches):
    if not matches:
        raise PlanningError(f"Unknown or unobserved target: {phrase!r}.")
    if len(matches) != 1:
        raise PlanningError(f"Ambiguous target {phrase!r}: {', '.join(matches)}.")
    return matches[0]


def _item_id(phrase, world):
    matches = _matches(phrase, world["items"])
    if not matches and _words(phrase) in {"the object", "the item", "object", "item"}:
        matches = list(world["items"])
    return _one(phrase, matches)


def _destination(phrase, world):
    stations = _matches(phrase, world["stations"])
    rooms = _matches(phrase, world["rooms"])
    target = _one(phrase, stations + rooms)
    if rooms:
        station = world["rooms"][target].get("delivery_surface")
        if station is None:
            raise PlanningError(f"Room {target!r} has no designated delivery surface.")
        return station, True
    return target, False


def ground_command(command, world):
    """Return a validated goal tuple; a future language model can supply the same tuple."""
    validate_world(world)
    if not isinstance(command, str):
        raise PlanningError("The command must be text.")
    text = " ".join(command.lower().strip().rstrip(".!?").split())
    text = re.sub(r"^please[, ]+", "", text)
    text = re.sub(r",? please$", "", text)

    match = re.fullmatch(r"(open|close|shut) (.+)", text)
    if match:
        verb, phrase = match.groups()
        goal = ("is_open" if verb == "open" else "closed", _one(phrase, _matches(phrase, world["stations"])))
    elif match := re.fullmatch(r"(?:retrieve|take|remove|pick up|grab|grasp) (.+?) from (.+)", text):
        item = _item_id(match[1], world)
        source = _one(match[2], _matches(match[2], world["stations"]))
        if world["items"][item].get("at") != source:
            raise PlanningError(f"{item} is not recorded at the requested source {source}.")
        goal = ("robot_carrying", item)
    elif match := re.fullmatch(r"(?:pick up|grab|grasp|retrieve) (.+)", text):
        goal = ("robot_carrying", _item_id(match[1], world))
    elif match := re.fullmatch(r"(?:go|move|navigate) to (.+)", text):
        goal = ("robot-at", _destination(match[1], world)[0])
    elif match := re.fullmatch(r"(?:bring|take|deliver|carry|put|place|move|set) (.+?) (into|inside|in|onto|on|to) (.+)", text):
        item_phrase, prep, place_phrase = match.groups()
        item = _item_id(item_phrase, world)
        station, is_room = _destination(place_phrase, world)
        kind = world["stations"][station]["kind"]
        if prep in {"in", "into", "inside"} and not is_room:
            relation = "item_in"
        elif prep in {"on", "onto"}:
            if is_room:
                raise PlanningError("Choose a surface within the room for an 'on' request.")
            relation = "item_on"
        else:
            relation = "item_in" if kind == "container" else "item_on"
        goal = (relation, item, station)
    else:
        raise PlanningError("Unsupported request. Try 'bring ITEM to ROOM', 'put ITEM on SURFACE', "
                            "'put ITEM in CONTAINER', 'pick up ITEM', 'open/close CONTAINER', or 'go to STATION'.")
    validate_goal(world, goal)
    return goal


def validate_goal(world, goal):
    """Enforce argument counts and entity types before emitting a goal as PDDL."""
    if not isinstance(goal, (list, tuple)) or not goal or not all(isinstance(v, str) for v in goal):
        raise PlanningError(f"Invalid goal {goal!r}.")
    pred, *args = goal
    stations, items = world["stations"], world["items"]
    if pred in {"item_in", "item_on"} and len(args) == 2:
        kind = "container" if pred == "item_in" else "surface"
        if args[0] in items and stations.get(args[1], {}).get("kind") == kind:
            return
    if pred == "robot-at" and len(args) == 1 and args[0] in stations:
        return
    if pred == "robot_carrying" and len(args) == 1 and args[0] in items:
        return
    if pred in {"is_open", "closed"} and len(args) == 1 and stations.get(args[0], {}).get("kind") == "container":
        if stations[args[0]].get("always_open"):
            raise PlanningError(f"{args[0]} has no door to operate.")
        return
    raise PlanningError(f"Goal does not match observed entities and types: {tuple(goal)!r}.")


def _literal(fact):
    return "(" + " ".join(fact) + ")"


def _facts(world):
    facts = {("robot-at", world["robot_at"])}
    held = world.get("holding")
    facts.add(("robot_carrying", held) if held is not None else ("gripper_free",))
    for name, station in world["stations"].items():
        kind = station["kind"]
        if kind == "surface":
            facts.update({("surface", name), ("accessible", name)})
        if kind == "pickup":
            facts.add(("accessible", name))
        if kind == "container":
            facts.add(("container", name))
            if not station.get("always_open"):
                facts.add(("openable", name))
            if station["open"]:
                facts.update({("is_open", name), ("accessible", name)})
            else:
                facts.add(("closed", name))
    for name, item in world["items"].items():
        if name != held:
            station = item["at"]
            facts.add(("item-at", name, station))
            kind = world["stations"][station]["kind"]
            if kind in {"surface", "container"}:
                facts.add(("item_on" if kind == "surface" else "item_in", name, station))
    for start, end in world["connections"]:
        facts.update({("connected", start, end), ("connected", end, start)})
    return facts


def goal_satisfied(world, goal):
    validate_world(world)
    validate_goal(world, goal)
    return tuple(goal) in _facts(world)


def generate_problem(world, goal):
    """Serialize the observed semantic world and one checked goal deterministically."""
    validate_world(world)
    validate_goal(world, goal)
    groups = [(world["stations"], "station"), (world["items"], "item")]
    objects = "\n".join("    " + " ".join(sorted(names)) + " - " + kind for names, kind in groups if names)
    facts = "\n".join("    " + _literal(fact) for fact in sorted(_facts(world)))
    return (f"(define (problem pliny-request) (:domain pliny-home)\n  (:objects\n{objects})\n"
            f"  (:init\n{facts})\n  (:goal {_literal(goal)})\n)\n")


def solve_problem(problem_text, timeout=30, *, shortest=False):
    """Run the installed course Fast Downward backend on the serialized PDDL."""
    try:
        from unified_planning.io import PDDLReader
        driver = resources.files("up_fast_downward").joinpath("downward", "fast-downward.py")
    except ImportError as error:
        raise PlanningError("Install unified-planning and up-fast-downward in the running Python environment.") from error
    reader = PDDLReader()
    problem = reader.parse_problem_string(DOMAIN_PATH.read_text(encoding="utf-8"), problem_text)
    # The driver creates output.sas in its current directory. Isolate each request
    # so simultaneous callers can plan from a shared or read-only course folder.
    with tempfile.TemporaryDirectory(prefix="pliny-plan-") as td, resources.as_file(driver) as entry:
        tmp = Path(td)
        (tmp / "problem.pddl").write_text(problem_text, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, str(entry), "--alias", "seq-opt-lmcut" if shortest else "lama-first", "--overall-time-limit", f"{int(timeout)}s",
                 "--plan-file", "plan", str(DOMAIN_PATH.resolve()), "problem.pddl"],
                cwd=tmp, capture_output=True, text=True, timeout=timeout + 5)
        except subprocess.TimeoutExpired as error:
            raise PlanningError(f"No executable plan within {timeout} seconds.") from error
        plan_file = tmp / "plan"
        if result.returncode != 0 or not plan_file.is_file():
            diagnostic = (result.stderr.strip() or result.stdout.strip()).splitlines()
            detail = " ".join(diagnostic[-4:])[:400]
            raise PlanningError(f"No executable plan (Fast Downward exit {result.returncode}): {detail}")
        plan = reader.parse_plan(problem, str(plan_file))
    return [(action.action.name, *(arg.object().name for arg in action.actual_parameters))
            for action in plan.actions]


def transition(world, action):
    """Compute a candidate result; a physical executor must verify it before commitment."""
    validate_world(world)
    if not isinstance(action, (list, tuple)) or not action or not all(isinstance(v, str) for v in action):
        raise PlanningError(f"Invalid action {action!r}.")
    verb, *args = action
    robot, held = world["robot_at"], world.get("holding")
    candidate = copy.deepcopy(world)
    if verb == "move" and len(args) == 2:
        src, dst = args
        if src == robot and any((src, dst) in {(a, b), (b, a)} for a, b in world["connections"]):
            candidate["robot_at"] = dst
            return candidate
    if verb in {"open", "close"} and args == [robot] and held is None:
        station = candidate["stations"][robot]
        if station["kind"] == "container" and not station.get("always_open") and station["open"] == (verb == "close"):
            station["open"] = verb == "open"
            return candidate
    if verb in {"grab", "place_on", "place_in"} and len(args) == 2:
        item, station_id = args
        station = world["stations"].get(station_id, {})
        if item in world["items"] and station_id == robot:
            accessible = station["kind"] in {"surface", "pickup"} or station.get("open", False)
            if verb == "grab" and held is None and world["items"][item]["at"] == station_id and accessible:
                candidate["holding"] = item
                candidate["items"][item]["at"] = None
                return candidate
            can_place = ((verb == "place_on" and station["kind"] == "surface")
                         or (verb == "place_in" and station["kind"] == "container" and accessible))
            if can_place and held == item:
                candidate["holding"] = None
                candidate["items"][item]["at"] = station_id
                return candidate
    raise PlanningError(f"Action preconditions failed: {tuple(action)!r}.")
