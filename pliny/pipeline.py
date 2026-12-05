"""Typed request -> validated goal -> PDDL -> verified simulation actions."""

import copy
import json
from pathlib import Path

from . import planning


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_request(command, world, out, *, backend=None, ground=planning.ground_command, on_event=None, shortest=False):
    """Run one request. `ground` is the replaceable language interpretation boundary.

    The output directory belongs to this one request. A failure records every
    completed step, then propagates to the caller. The backend verifies its own
    action postconditions and raises on failure.
    """
    out = Path(out)
    state = copy.deepcopy(world)
    report = {"command": command, "status": "starting", "mode": "physics" if backend else "plan-only",
              "actions": []}

    def save():
        write_json(out / "report.json", report)

    def announce(message):
        if on_event is not None:
            on_event(message)

    try:
        write_json(out / "initial-world.json", state)
        goal = tuple(ground(command, copy.deepcopy(state)))
        planning.validate_goal(state, goal)
        report["goal"] = goal
        problem = planning.generate_problem(state, goal)
        (out / "domain.pddl").write_text(planning.DOMAIN_PATH.read_text(), encoding="utf-8")
        (out / "problem.pddl").write_text(problem, encoding="utf-8")
        plan = planning.solve_problem(problem, shortest=shortest)
        write_json(out / "plan.json", plan)
        report["plan"] = plan
        # Check the entire plan against the executor's preconditions before moving.
        predicted = state
        for action in plan:
            predicted = planning.transition(predicted, action)
        if not planning.goal_satisfied(predicted, goal):
            raise RuntimeError("The returned plan does not achieve the requested goal")
        announce("Plan: " + (" → ".join(" ".join(a) for a in plan) or "goal already satisfied"))
        report["status"] = "planned"
        save()
    except Exception as error:
        report.update(status="failed", error=str(error))
        write_json(out / "last-confirmed-world.json", state)
        save()
        raise

    if backend is None:
        return report
    return execute_plan(report, state, out, backend=backend, on_event=on_event)


def execute_plan(report, world, out, *, backend=None, on_event=None):
    """Consume an approved plan without invoking the grounder or planner again."""
    if report.get("status") != "planned" or report.get("actions"):
        raise ValueError("Only a new, unexecuted plan can be confirmed")
    out = Path(out)
    state = copy.deepcopy(world)
    goal, plan = report["goal"], report["plan"]
    report["mode"] = "physics" if backend is not None else "symbolic"

    def save():
        write_json(out / "report.json", report)

    try:
        for action in plan:
            step = {"action": action, "status": "executing"}
            report["actions"].append(step)
            report["status"] = "running"
            save()
            if on_event:
                on_event(("Executing " if backend is not None else "Simulating ") + " ".join(action))
            candidate = planning.transition(state, action)
            if backend is not None:
                evidence = backend.execute(tuple(action))
                if not isinstance(evidence, dict) or not evidence or evidence.get("verified") is False:
                    raise RuntimeError(f"Missing or failed execution evidence for {action}")
                step["evidence"] = evidence
            step["status"] = "completed"
            state = candidate
            save()

        if backend is not None:
            result = backend.verify(goal)
            report["verification"] = result
            if not isinstance(result, dict) or result.get("verified") is not True:
                raise RuntimeError(f"Physical goal verification failed: {goal}")
            report["status"] = "verified"
        else:
            if not planning.goal_satisfied(state, goal):
                raise RuntimeError(f"Symbolic goal was not achieved: {goal}")
            report["status"] = "simulated"
        write_json(out / "final-world.json", state)
        save()
        return report
    except Exception as error:
        report.update(status="failed", error=str(error))
        if report["actions"] and report["actions"][-1]["status"] == "executing":
            report["actions"][-1]["status"] = "failed"
        write_json(out / "last-confirmed-world.json", state)
        save()
        raise
