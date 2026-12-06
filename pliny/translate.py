"""Translate a typed household request against a saved survey and solve its PDDL problem."""

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler

from .pipeline import run_request, write_json
from .planning import PlanningError

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_COURSE_WORLD = PROJECT / "maps" / "course-house" / "initial-world.json"
MODEL_ALIAS = "pliny-qwen3-4b"


@contextmanager
def local_server(out):
    """Load the project model on loopback for this request and release it afterwards."""
    runtime = PROJECT / ".local-llm"
    binary = runtime / "bin" / "llama-server"
    weights = PROJECT / "models" / "llm" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    if not binary.is_file() or not weights.is_file():
        raise PlanningError(
            "Local model or runtime missing. Run bash tools/setup_local_llm.sh once."
        )

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = [
        str(binary),
        "--model",
        str(weights),
        "--alias",
        MODEL_ALIAS,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        "4096",
        "--parallel",
        "1",
        "--threads",
        "6",
    ]
    # Vulkan may enumerate the integrated graphics before the laptop's RTX GPU.
    devices = subprocess.run(
        [str(binary), "--list-devices"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=15,
    )
    accelerator = next(
        (
            line.partition(":")[0].strip()
            for line in devices.stdout.splitlines()
            if line.strip().startswith("Vulkan") and "NVIDIA" in line
        ),
        None,
    )
    # Disabling device selection too keeps CPU fallback independent of VRAM.
    attempts = [(None, ["--device", "none", "--gpu-layers", "0"])]
    if accelerator:
        attempts.insert(0, (accelerator, ["--device", accelerator, "--gpu-layers", "99"]))
    client = build_opener(ProxyHandler({}))
    log_path = out / "llama-server.log"
    with log_path.open("w") as log:
        for device, flags in attempts:
            print(f"Starting local Qwen on {device or 'CPU'}", file=log, flush=True)
            proc = subprocess.Popen(cmd + flags, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        failure = log_path.read_text(errors="replace").lower()
                        if device and any(tag in failure for tag in (
                            "outofdevicememory", "out_of_device_memory", "out of device memory",
                            "out of memory", "failed to allocate",
                        )):
                            print("GPU allocation failed; retrying on CPU.", file=log, flush=True)
                            break
                        raise PlanningError(
                            f"Local model server exited with code {proc.returncode}. See {log_path}"
                        )
                    try:
                        with client.open(base + "/health", timeout=1) as response:
                            healthy = json.load(response).get("status") == "ok"
                    except (URLError, TimeoutError, ConnectionError):
                        healthy = False
                    if healthy:
                        yield base + "/v1"
                        return
                    time.sleep(0.15)
                else:
                    raise PlanningError(f"Timed out loading the local model. See {log_path}")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m pliny translate", description=__doc__)
    parser.add_argument("request", help="Typed instruction to Stretch")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument(
        "--survey", type=Path, help="Plan against a saved PLINY survey instead of the stock course world"
    )
    sources.add_argument("--world", type=Path, help="Use an existing symbolic world JSON")
    parser.add_argument(
        "--out", type=Path, help="New output directory for the PDDL, interpretation and plan"
    )
    parser.add_argument(
        "--server", help="Reuse a running local llama.cpp server, e.g. http://127.0.0.1:8080/v1"
    )
    args = parser.parse_args(argv)
    if not args.request.strip():
        parser.error("Type a household request.")
    out = (
        (args.out or PROJECT / "runs" / datetime.now().strftime("request-%Y%m%d-%H%M%S-%f"))
        .expanduser()
        .resolve()
    )
    try:
        out.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.exit(2, f"Could not create the run directory: {error}\n")
    print(f"Run directory: {out}", flush=True)
    try:
        from .local_grounding import LocalGrounder

        input_path = (args.survey or args.world or DEFAULT_COURSE_WORLD).expanduser().resolve()
        if not args.survey:
            world = json.loads(input_path.read_text(encoding="utf-8"))
        else:
            from .survey_world import load_survey_world

            world = load_survey_world(input_path)

        server = nullcontext(args.server) if args.server else local_server(out)
        with server as address:
            grounder = LocalGrounder(base_url=address, model=MODEL_ALIAS)
            try:
                report = run_request(
                    args.request,
                    world,
                    out,
                    ground=grounder,
                    on_event=lambda line: print(line, flush=True),
                )
            finally:
                if grounder.interpretation:
                    interpretation = dict(grounder.interpretation)
                    interpretation["survey" if args.survey else "world"] = str(input_path)
                    write_json(out / "interpretation.json", interpretation)
        print(f"Goal: ({' '.join(report['goal'])})\nPDDL: {out / 'problem.pddl'}", flush=True)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        if not (out / "report.json").exists():
            write_json(
                out / "report.json",
                dict(command=args.request, mode="plan-only", status="failed", error=str(error)),
            )
        print(f"Could not plan this request: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
