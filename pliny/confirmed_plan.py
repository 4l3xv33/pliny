"""Prepare and confirm local household plans against one session's world state."""

import copy
import json
import re
from contextlib import nullcontext
from pathlib import Path

from . import planning
from .local_grounding import LocalGrounder
from .pipeline import execute_plan, run_request, write_json
from .translate import DEFAULT_COURSE_WORLD, MODEL_ALIAS, local_server


def verify_spoken_item(command, goal, world):
    """Prevent a stock-object name from being dropped or replaced by the LLM."""
    from .survey_world import ITEM_ALIASES

    text = planning._words(command)
    for item, aliases in ITEM_ALIASES.items():
        if any(re.search(r"\b" + re.escape(planning._words(a)) + r"\b", text)
               for a in [item, *aliases]):
            if item not in world["items"] or item not in goal:
                raise planning.PlanningError(
                    f"The request names {item}; the grounded goal does not resolve that item."
                )


class VoicePlanner:
    def __init__(self, survey, out, server=None, execution="survey", world=None, viewer=False,
                 resume_exploration=None, course_map=None):
        if execution not in {"survey", "house", "course"}:
            raise ValueError("Choose survey, house, or course execution")
        if (resume_exploration is not None or course_map is not None) and execution != "course":
            raise ValueError("An exploration checkpoint or course navigation map requires course execution")
        if survey and world:
            raise ValueError("Choose either a survey directory or a world JSON")
        if execution != "survey" and (survey or world):
            raise ValueError("House physics uses its own live state, which differs from the survey")
        if viewer and execution == "survey":
            raise ValueError("The MuJoCo viewer requires house execution")
        self.out = Path(out)
        self.server = server
        self.execution = execution
        self.backend = None
        self.viewer = None
        self.pending = None
        self.blocked = False
        if execution != "survey":
            if execution == "course":
                from .course_physics import CoursePhysics

                self.backend = CoursePhysics(resume_exploration=resume_exploration, course_map=course_map)
            else:
                from .physics import KitchenPhysics

                self.backend = KitchenPhysics()
            try:
                if viewer:
                    from .apartment_viewer import open_apartment_viewer

                    self.viewer = open_apartment_viewer(self.backend.model, self.backend.data)
                    # Follow the physical base while preserving manual pan/orbit.
                    base_position = self.backend.data.body("base_link").xpos
                    previous = base_position.copy()

                    def follow():
                        if self.viewer.is_running():
                            with self.viewer.lock():
                                self.viewer.cam.lookat[:] += base_position - previous
                            previous[:] = base_position
                            self.viewer.sync()

                    self.backend.on_motion = follow
                self.world = self.backend.world
            except BaseException:
                self.close()
                raise
        elif survey:

            from .survey_world import load_survey_world

            self.world = load_survey_world(survey)
        else:
            self.world = json.loads(Path(world or DEFAULT_COURSE_WORLD).read_text(encoding="utf-8"))
        planning.validate_world(self.world)

    def prepare(self, command, run_dir):
        if self.blocked:
            raise RuntimeError("Restart the house simulation after a failed physical action")
        if self.pending is not None:
            raise RuntimeError("Confirm or cancel the current plan first")
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        if (run_dir / "report.json").exists():
            raise ValueError("This request directory already contains a plan")
        server = nullcontext(self.server) if self.server else local_server(run_dir)
        with server as address:
            grounder = LocalGrounder(base_url=address, model=MODEL_ALIAS)
            try:
                def ground(text, world):
                    goal = grounder(text, world)
                    if self.execution == "course":
                        verify_spoken_item(text, goal, world)
                    return goal

                report = run_request(command, self.world, run_dir, ground=ground,
                                     shortest=self.execution == "course")
            finally:
                if grounder.interpretation:
                    write_json(run_dir / "interpretation.json", grounder.interpretation)
        self.pending = (run_dir, report)
        return copy.deepcopy(report)

    def cancel(self):
        if self.pending is not None:
            run_dir, report = self.pending
            report["status"] = "cancelled"
            write_json(run_dir / "report.json", report)
            self.pending = None

    def confirm(self, on_event=None):
        if self.pending is None:
            raise RuntimeError("No new plan awaiting confirmation")
        run_dir, report = self.pending
        self.pending = None
        try:
            report = execute_plan(report, self.world, run_dir, backend=self.backend, on_event=on_event)
            self.world = json.loads((run_dir / "final-world.json").read_text(encoding="utf-8"))
        except Exception:
            # A failed physical action can leave the scene between symbolic states.
            self.blocked = self.backend is not None
            raise
        return report

    def close(self):
        self.cancel()
        if self.viewer is not None:
            self.backend.on_motion = None
            self.viewer.close()
            self.viewer = None
        if self.backend is not None:
            self.backend.close()
            self.backend = None
