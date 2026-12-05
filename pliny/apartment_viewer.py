"""Spectator view shared by the survey and voice launches."""

def open_apartment_viewer(model, data):
    """Open the same unobstructed robot-centered view for surveys and voice sessions."""
    import mujoco.viewer

    viewer = mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False
    )
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = data.body("base_link").xpos + [0, 0, 0.42]
        viewer.cam.distance = 4.4
        viewer.cam.azimuth = 124
        viewer.cam.elevation = -78
        viewer.opt.geomgroup[3] = 0
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
    viewer.sync()
    return viewer
