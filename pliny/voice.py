"""Accept household requests from the Atom microphone or RViz panel."""

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from .translate import PROJECT

RECORDINGS = Path.home() / "Music" / "PLINY recordings"


def describe(words):
    op, *args = words
    names = [x.replace("-", " ").replace("_", " ") for x in args]
    formats = {
        "move": "Move from the {} to the {}", "grab": "Pick up the {} from the {}",
        "place_on": "Place the {} on the {}", "place_in": "Place the {} in the {}",
        "item_on": "Place the {} on the {}", "item_in": "Place the {} in the {}",
        "open": "Open the {}", "is_open": "Open the {}", "close": "Close the {}",
        "closed": "Close the {}", "robot_carrying": "Hold the {}",
    }
    if op in formats:
        return formats[op].format(*names)
    return " ".join([op.replace("_", " "), *names])


def outcome(goal):
    predicate, *names = goal
    names = [name.replace("-", " ") for name in names]
    formats = {"item_on": "The {} is on the {}.", "item_in": "The {} is in the {}.",
               "is_open": "The {} is open.", "closed": "The {} is closed.",
               "robot_carrying": "Stretch is holding the {}."}
    return formats[predicate].format(*names) if predicate in formats else "Goal reached."


def decision(text):
    normalized = " ".join(re.findall(r"[a-z]+", text.lower()))
    if normalized in ("yes", "yes please"):
        return True
    if normalized in ("no", "no thanks", "no thank you"):
        return False
    return None


class Inbox:
    """Each listening turn accepts a new completed WAV, ignoring earlier button holds."""

    def __init__(self, folder, session_folder=None):
        self.folder = folder
        self.session_folder = session_folder

    def snapshot(self):
        return {p.stem for p in self.folder.glob("PLINY-*") if p.suffix in (".wav", ".part")}

    def next(self, seen, running):
        while running():
            for path in sorted(self.folder.glob("PLINY-*.wav")):
                if path.stem not in seen:
                    if self.session_folder is not None:
                        # Claim only a recording accepted for this listening turn.
                        # The shared receiver can continue serving other callers.
                        return Path(shutil.move(path, self.session_folder / path.name))
                    return path
            time.sleep(0.1)
        raise KeyboardInterrupt


class Speech:
    def __init__(self, speaker):
        self.speaker = speaker
        self.python = PROJECT / ".local-llm/speech-venv/bin/python"
        self.helper = PROJECT / "pliny/voice_speech.py"
        self.receiver = PROJECT / "tools/receive_atom.py"
        if not self.python.is_file():
            raise RuntimeError(f"Missing local speech environment: {self.python}. Run bash tools/setup_speech.sh")

    def run(self, command, **kwargs):
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=120, env=dict(os.environ, HF_HUB_OFFLINE="1"), **kwargs)
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout).strip()[-1000:] or str(command))
        return result.stdout.strip()

    def transcribe(self, path):
        return self.run([self.python, self.helper, "transcribe", path])

    def say(self, text, path):
        self.run([self.python, self.helper, "speak", path], input=text)
        player = ([sys.executable, self.receiver, "--play", path] if self.speaker == "atom"
                  else ["aplay", "-q", path])
        self.run(player)


def execute_confirmed(args, planner, command, run, event):
    report = planner.prepare(command, run)
    goal = describe(report["goal"])
    plan = report["plan"]
    steps = " -> ".join(describe(step) for step in plan) or "Goal already satisfied"
    event(f"Goal: {goal} ({' '.join(report['goal'])})")
    event(f"Plan to Accomplish Goal: {steps}")
    mode = ("saved-world simulation" if args.execution == "survey"
            else "MuJoCo simulation")
    event(f"Running the plan in the {mode}.")
    result = planner.confirm(on_event=event)
    if result["status"] == "verified":
        message = f"Completed and verified in MuJoCo. {outcome(report['goal'])}"
    elif result["status"] == "simulated":
        message = f"In the saved-world simulation: {outcome(report['goal'])}"
    else:
        raise RuntimeError(f"Execution returned {result['status']}.")
    return message


def conversation(args, planner, speech, inbox, event, running):
    while running():
        seen = inbox.snapshot()
        event("Waiting for user command...")
        command_file = inbox.next(seen, running)
        run = args.out / datetime.now().strftime("request-%Y%m%d-%H%M%S-%f")
        try:
            command = speech.transcribe(command_file)
            if not command:
                event("No speech detected. Hold the button while speaking and try again.")
                continue
            event(f"Received the following user command: {command}")
            run.mkdir(parents=True, exist_ok=False)
            event("Confirm the transcript before planning. Please say Yes or No.")
            prompt = f"I heard: {command} Is that correct? Please say yes or no."
            speech.say(prompt, run / "confirmation.wav")
            while running():
                seen = inbox.snapshot()
                event("Waiting for confirmation. Hold the button and say Yes or No.")
                answer_file = inbox.next(seen, running)
                answer = speech.transcribe(answer_file)
                event("Received confirmation: " + (answer or "[no speech detected]"))
                choice = decision(answer)
                if choice is not None:
                    break
                speech.say("Please say just yes or no.", run / "retry.wav")
            else:
                return
            (run / "confirmation.json").write_text(json.dumps({
                "command": command, "command_audio": str(command_file), "answer": answer,
                "answer_audio": str(answer_file), "confirmed": choice,
            }, indent=2) + "\n")
            if not choice:
                message = "Cancelled. Please give me a new command."
            else:
                event("Transcript confirmed. Planning the request.")
                message = execute_confirmed(args, planner, command, run, event)
            event(message)
            speech.say(message, run / "result.wav")
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
            planner.cancel()
            event(f"Request error: {error}")
            if run.is_dir():
                try:
                    speech.say("I could not finish this request. Please check the RViz event log.",
                               run / "error.wav")
                except (RuntimeError, OSError, subprocess.SubprocessError) as playback_error:
                    event(f"Speech playback unavailable: {playback_error}")


def typed_conversation(args, planner, panel, event, running):
    while running():
        event("Waiting for a typed command in RViz...")
        command = panel.read("command", running)
        run = args.out / datetime.now().strftime("request-%Y%m%d-%H%M%S-%f")
        try:
            event(f"Received the following user command: {command}")
            run.mkdir(parents=True, exist_ok=False)
            event("Confirm the command in RViz before planning. Select Yes or No.")
            while True:
                answer = panel.read("confirm", running, command)
                event(f"Received confirmation: {answer}")
                choice = decision(answer)
                if choice is not None:
                    break
                event("Select Yes or No to confirm the command in RViz.")
            (run / "confirmation.json").write_text(json.dumps({
                "input": "rviz", "command": command, "answer": answer, "confirmed": choice,
            }, indent=2) + "\n")
            if choice:
                event("Command confirmed. Planning the request.")
                event(execute_confirmed(args, planner, command, run, event))
            else:
                event("Cancelled. Please give me a new command.")
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
            planner.cancel()
            event(f"Request error: {error}")


def main(argv=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from std_msgs.msg import String
    from .confirmed_plan import VoicePlanner

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--survey", type=Path)
    source.add_argument("--world", type=Path)
    parser.add_argument("--resume-exploration", type=Path, help="Continue from a finished course survey")
    parser.add_argument("--course-map", type=Path, help="Course survey directory for navigation")
    parser.add_argument("--server")
    parser.add_argument("--rviz-input", metavar="TOPIC_BASE", help="Accept typed RViz requests on this ROS topic base")
    parser.add_argument("--recordings", type=Path, help="Read new WAV files from an external inbox")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--speaker", choices=["atom", "laptop"], default="atom")
    parser.add_argument("--execution", choices=["survey", "house", "course"], default="survey")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args(argv)
    if args.execution != "survey" and (args.survey or args.world):
        parser.error("House execution uses the MuJoCo scene as its world.")
    with ExitStack() as resources:
        if args.out is None:
            args.out = Path(resources.enter_context(TemporaryDirectory(prefix="pliny-voice-")))
        args.out = args.out.expanduser().resolve()
        args.out.mkdir(parents=True, exist_ok=True)
        if not args.rviz_input:
            capture_to = args.out if args.recordings is None else None
            args.recordings = (args.recordings or RECORDINGS).expanduser().resolve()
            args.recordings.mkdir(parents=True, exist_ok=True)
            lock = resources.enter_context((args.recordings / ".pliny-voice.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(1, "Another voice session is already listening here.\n")
            speech = Speech(args.speaker)
        rclpy.init(args=[])
        node = rclpy.create_node("pliny_voice")
        pub = node.create_publisher(String, "/pliny/events", QoSProfile(
            depth=100, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL))

        def event(message):
            message = str(message)
            print(message, flush=True)
            if rclpy.ok():
                pub.publish(String(data=message))
            with (args.out / "events.jsonl").open("a") as log:
                print(json.dumps({"time": datetime.now().astimezone().isoformat(),
                                  "message": message}), file=log)

        planner = None
        display = None
        try:
            planner = VoicePlanner(args.survey, args.out, server=args.server, execution=args.execution,
                                   world=args.world, viewer=args.viewer,
                                   resume_exploration=args.resume_exploration, course_map=args.course_map)
            if args.resume_exploration:
                event("Exploration complete. Resumed Stretch at its final survey position.")
            if args.execution == "course":
                from .course_display import CourseDisplay

                display = CourseDisplay(node, planner.backend)
            elif planner.backend is not None:
                from .house_display import attach_house_display
                attach_house_display(node, planner.backend)
            def running():
                if not rclpy.ok() or (planner.viewer and not planner.viewer.is_running()):
                    return False
                if display:
                    display.update()
                return True

            if args.rviz_input:
                from .rviz_input import RvizInput

                panel = RvizInput(node, args.rviz_input)
                typed_conversation(args, planner, panel, event, running)
                return

            if args.speaker == "atom" or args.recordings == RECORDINGS:
                previous_error = None
                while running():
                    try:
                        speech.run([sys.executable, speech.receiver, "--ensure"])
                        break
                    except RuntimeError as error:
                        if str(error) != previous_error:
                            event(f"Waiting for the Atom USB connection. {error}")
                            previous_error = str(error)
                        time.sleep(1)
            if running():
                conversation(args, planner, speech, Inbox(args.recordings, capture_to), event, running)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            if display:
                display.close()
            if planner:
                planner.close()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
