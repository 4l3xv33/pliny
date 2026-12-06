"""Transfer an explored course simulation between the vision and ROS Python environments."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def _signature(model):
    return {
        "model_names_sha256": hashlib.sha256(model.names).hexdigest(),
        "mujoco_version": mujoco.__version__,
        "state_spec": int(STATE),
    }


def save_course_state(folder, sim, map_pose):
    size = mujoco.mj_stateSize(sim.model, STATE)
    state = np.empty(size)
    mujoco.mj_getState(sim.model, sim.data, state, STATE)
    destination = Path(folder) / "course-state.npz"
    staging = destination.with_suffix(".tmp")
    with staging.open("wb") as file:
        np.savez_compressed(file, state=state, signature=json.dumps(_signature(sim.model)),
                            map_pose=map_pose, world_trace=np.asarray(sim._trace))
    staging.replace(destination)


def resume_course_state(folder, model, data):
    folder = Path(folder)
    manifest = json.loads((folder / "exploration.json").read_text())
    live = json.loads((folder / "live-run.json").read_text())
    if (manifest.get("layout"), manifest.get("status"), live.get("status")) != ("course", "finished", "finished"):
        raise ValueError("Only a finished survey of the instructor's course scene can start an Atom session")
    with np.load(folder / "course-state.npz", allow_pickle=False) as saved:
        state, pose, trace = saved["state"], saved["map_pose"], saved["world_trace"]
        signature = json.loads(str(saved["signature"]))
        signature.pop("course_sha256", None)  # Legacy checkpoints included the source XML digest.
        if signature != _signature(model):
            raise ValueError("The exploration checkpoint and the current MuJoCo course model differ")
        if (state.shape != (mujoco.mj_stateSize(model, STATE),) or pose.shape != (3,)
                or trace.ndim != 2 or trace.shape[1] != 3 or not len(trace)
                or not all(np.isfinite(a).all() for a in (state, pose, trace))):
            raise ValueError("Invalid MuJoCo exploration checkpoint dimensions or values")
        mujoco.mj_setState(model, data, state, STATE)
    mujoco.mj_forward(model, data)
    return pose, trace
