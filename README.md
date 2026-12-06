# README

PLINY accepts natural language prompts and performs autonomous robotic tasks with a Stretch 3 in MuJoCo.

## Requirements

Environment requirements found in [course repo](https://github.com/dporfirio/cs685_fall26_materials).

## Initial Setup

1. Clone PLINY with `git clone https://github.com/4l3xv33/pliny.git ~/ament_ws/src/pliny`.
2. Install the task planner with `/usr/bin/python3 -m pip install --user unified-planning==1.3.0 up-fast-downward==1.0.0`.
3. Run `cd ~/ament_ws/src/pliny`, then `./tools/setup_local_llm.sh` to download Qwen.
4. This should be in your `~/.bashrc` but if it's not somehow then source ROS 2 Humble with `source /opt/ros/humble/setup.bash`.
5. Build PLINY. Run `cd ~/ament_ws`, then `PYTHONNOUSERSITE=1 colcon build --packages-select pliny`.
6. After the build, run `source ~/ament_ws/install/setup.bash` in the same terminal.

## Usage

**Basic Robot Commands, No Atom**

1. Use the terminal from setup. In a new terminal, run `source /opt/ros/humble/setup.bash`, then `source ~/ament_ws/install/setup.bash`.

2. Open RViz2 and MuJoCo with the bundled map of the professor’s house. I like to put RViz on the left and MuJoCo on the right.

   ```bash
   ros2 launch pliny pliny.launch.py mode:=command map:="$HOME/ament_ws/src/pliny/maps/known-env" voice:=false
   ```

   Shortcut from `~/ament_ws/src/pliny`: `make demo-command-no-voice`.

3. Next, you'll notice that on the left-pane of RViz, it's prompting you to enter what you want the robot to do. You can type something like, "can you grab the water bottle from the sink and put it in the bedroom?". Just hit yes to confirm, and then the robot should execute the action.

**Basic SLAM Exploration, No Atom**

1. So the above shows the robot executing tasks in the environment, but how did the robot actually SLAM out the environment in the first place? Will discuss details of how it works later in the README, but here I will show the commands. Exploration runs autonomously with the Atom unplugged. The `voice` flag only applies in command mode.

2. Then to SLAM the environment, you're actually going to need Yolo and Segformer, so run `cd ~/ament_ws/src/pliny`, then `./tools/setup_vision.sh` to get them downloaded and also install their dependencies. Packaged in this repo is also a fine-tuned version of Yolo for specific objects in this environment (water bottle, milk carton, jam jar) - no Aruco markers needed.

3. In your sourced ROS terminal, run the command below to explore the professor’s house from scratch. The `xml` argument selects the MuJoCo scene. For `map`, choose a new or empty output directory.

   ```bash
   ros2 launch pliny pliny.launch.py mode:=explore \
     xml:="$HOME/ament_ws/src/cs685_fall26_materials/casas/large_house/large_house.xml" \
     map:="$HOME/pliny-maps/large-house"
   ```

   From `~/ament_ws/src/pliny`, `make demo-explore` explores the same house and saves to `./maps/demo`. This folder must also be new or empty.

4. Watch Stretch move in MuJoCo and build the map in RViz2. When exploration finishes successfully, PLINY saves the map to the selected folder and exits.

5. To give Stretch a typed command using that map, start a new launch in the same terminal.

   ```bash
   ros2 launch pliny pliny.launch.py mode:=command map:="$HOME/pliny-maps/large-house" voice:=false
   ```

   If you used `make demo-explore`, run `make demo-command-no-voice MAP=./maps/demo` from `~/ament_ws/src/pliny` to use that map.

**For Atom Control**

1. This is the fun part - if you have an Atom Voice S3R, you can control the robot using voice.

2. For the TTS and STT, you're going to need local models for that, so from `~/ament_ws/src/pliny`, run `./tools/setup_speech.sh` to install Whisper and the Piper Lessac voice.

3. Install Arduino IDE if you don't have it, install the M5Stack board package and the M5Unified and M5GFX libraries. Select your Atom board and USB port. If the board isn't popping up in your Arduino IDE Board Manager, add the repo with `CTRL + ,` and then adding the URL `https://static-cdn.m5stack.com/resource/arduino/package_m5stack_index.json`.

4. Open [PlinyAtom.ino](arduino/PlinyAtom/PlinyAtom.ino) and upload it to the Atom.

5. On our laptop, plug in the Atom and grant access to its usual port.

   ```bash
   sudo setfacl -m u:"$USER":rw /dev/ttyACM0
   ```

   If you’re using a different Atom, find its device name with `ls -l /dev/serial/by-id/`. Use `/dev/serial/by-id/YOUR_DEVICE` in the permission command above, replacing `YOUR_DEVICE` with that name. Before the first launch, tell the receiver which Atom to open with `systemctl --user set-environment PLINY_ATOM_PORT=/dev/serial/by-id/YOUR_DEVICE`.

6. In your sourced ROS terminal, start command mode with the bundled map. Command mode uses the Atom by default. Set `voice:=false` to type in RViz2 instead.

   ```bash
   ros2 launch pliny pliny.launch.py mode:=command map:="$HOME/ament_ws/src/pliny/maps/known-env"
   ```

   Shortcut from `~/ament_ws/src/pliny`: `make demo-command-voice`.

   Hold the Atom button to speak and release it when you’re done. Hold it again to confirm with “yes” or “no.”

**Note: In this current version, the Atom needs to be plugged into the laptop.**

## Conceptual Overview

### SLAM Exploration and Understanding of the Environment

So what's actually happening when you run the command for SLAM exploration?

When Stretch 3 is first being asked to explore an environment, it knows nothing at all about it. It doesn't know the shape of the environment, the objects in it, or where the robot currently is in the space whether that's in the center of it or in the corner.

Therefore, the first thing it needs to do is start performing SLAM, which is Simultaneous Localization and Mapping. The way it does this is by navigating around while simultaneously using its laser scanner. With a physical time-of-flight lidar, the light travels to an object and back, so the distance to the object is half the round-trip travel time multiplied by the speed of light. In MuJoCo, Stretch gets simulated range measurements. It combines those measurements with wheel odometry to estimate its pose and build the map.

But how does the robot know where to navigate? The robot uses frontier-based exploration in order to continuously navigate towards unexplored territory. Unexplored territory is prioritized based on distance (lower is better) and size (higher is better). A* chooses a route to the selected frontier. Driving close to obstacles costs more, so Stretch may take a slightly longer path with more clearance. Exploration finishes when Stretch can find no reachable frontier or inspection target that meets its criteria.

Concurrently, while Stretch 3 is navigating and exploring this space, Stretch's camera is also capturing images. Those images are immediately passed to stock yolo, segformer, and our finetuned yolo. For example, a picture taken by Stretch in the kitchen might result in yolo putting a bounding box around the oven, segformer labeling a cabinet, and the finetuned yolo putting a bounding box around the jam jar.

For the jam jar, PLINY samples depth at 25 locations in a 5×5 grid across the middle of its bounding box. It uses Stretch’s estimated pose to place the jar on the map. Seeing the jar again can refine the jar’s position. Stretch estimates its own position from lidar and wheel odometry.

But how does the robot know that it's in the kitchen? If the user says "take the jam jar to the kitchen", how does the robot know what that is? To approach that we used relevant objects to categorize the rooms - for example, the presence of a fridge makes it more likely that a room is the kitchen and the presence of a bed makes it more likely that a room is the bedroom. The exception to this rule is the hallway, which doesn't have any furniture, and so we used the shape - a room that is more than twice as long as it is wide is more likely to be the hallway.

A reasonable question is also - how does the robot know that a room is a room? How does it know that the living room and kitchen are distinct regions? This was approached by the robot identifying a gap in what would otherwise be one long straight line. If that gap appears to about the size of a doorway, then it considers that it may be a doorway. Then, after complete exploration, it considers all those doors closed, and considers in that scenario, how many patches of floor would there still be - each patch of floor is a room.

PLINY saves the finished map in the folder you specify with `map:=`. When you launch with `mode:=command` and pass that same folder with `map:=`, PLINY loads the saved map and uses its scene reference to open the original environment in MuJoCo.

### Executing Commands

So what happens when you launch with `mode:=command`?

With the Atom, hold the button and say something like “Please bring the water bottle from the kitchen to the living room.” PLINY shows what it heard in RViz and asks you to confirm. Hold the button again and say “yes” to proceed or “no” to try again. If you launched with `voice:=false`, type the request in RViz and select **Yes** or **No** there.

If the user confirms the prompt, then Qwen converts that prompt into a goal statement for the problem.pddl. The other components of the problem.pddl like the domain, objects, and init are populated programmatically.

RViz shows the goal and the sequence of actions Fast Downward planned to reach it. Stretch then executes those actions in MuJoCo, and you can follow its progress in RViz.  

## File Tree

```
pliny/
├── arduino/
│   └── PlinyAtom/
│       ├── PlinyAtom.ino  # uploaded to atom via arduino ide, tts & stt
│       └── greeting_audio.h  # compiled greeting audio
├── config/
│   └── exploration.rviz  # map, point cloud, room outlines, and command panel
├── launch/
│   └── pliny.launch.py  # launch entry point for explore and command modes
├── maps/
│   └── known-env/
│       ├── exploration.json  # map origin and scene XML reference
│       ├── initial-world.json  # starting objects and locations for symbolic planning
│       ├── map.pgm  # surveyed 2D occupancy grid of the explored house
│       ├── map.yaml  # grid image, resolution, origin, and occupancy thresholds
│       ├── rooms.json  # room boundaries, names, and supporting observations
│       ├── semantic-map.json  # objects and surfaces located in the map frame
│       ├── semantic-surfaces.ply  # colored 3D point cloud with surface labels
│       └── surface-votes.npz  # accumulated class votes and colors per 3D map cell
├── models/
│   ├── llm/
│   │   └── Qwen3-4B-Instruct-2507-Q4_K_M.gguf  # retrieved with tools/setup_local_llm.sh
│   ├── object-detection/
│   │   ├── household-yolov8n.pt  # fine-tuned detector for the jar, bottle, and milk container
│   │   └── yolov8n.pt  # retrieved with tools/setup_vision.sh
│   ├── semantic-segmentation/
│   │   └── segformer-b0/  # retrieved with tools/setup_vision.sh
│   ├── stt/
│   │   └── whisper-base.en/  # retrieved with tools/setup_speech.sh
│   └── tts/
│       └── piper-lessac/  # retrieved with tools/setup_speech.sh
├── pliny/
│   ├── __init__.py  # initializes the PLINY Python package
│   ├── __main__.py  # command-line entry point for a single task
│   ├── apartment_viewer.py  # opens the MuJoCo spectator window and camera setup
│   ├── assets.py  # resolves mesh and texture paths in scene XML
│   ├── cabinet.py  # cabinet door and docking simulation
│   ├── cabinet_jar.py  # jar placement and retrieval at the cabinet
│   ├── confirmed_plan.py  # plans and executes confirmed household requests
│   ├── course_bottle.py  # water-bottle grasp and release in the course scene
│   ├── course_display.py  # publishes the robot, camera, and movable objects to RViz
│   ├── course_handoff.py  # saves and restores MuJoCo simulation checkpoints
│   ├── course_physics.py  # executes household actions in the course scene
│   ├── course_route_map.py  # adds surveyed obstacles to the navigation grid
│   ├── course_scene.py  # loads the selected Stretch scene and its assets
│   ├── domain.pddl  # task-planning predicates, types, and actions
│   ├── drawer.py  # contact-driven kitchen drawer manipulation
│   ├── drive.py  # drives the base along a planned route
│   ├── exploration.py  # lidar SLAM, frontier selection, and path planning
│   ├── explore_sim.py  # simulated MuJoCo lidar, odometry, and RGB-D camera interface
│   ├── house.py  # builds a navigation grid from known scene geometry
│   ├── house_display.py  # publishes simulated house geometry and body poses
│   ├── live_explore.py  # coordinates live exploration and room updates
│   ├── live_ros.py  # publishes live survey data and events to ROS
│   ├── local_grounding.py  # maps requests to task goals using the local LLM
│   ├── mapping.py  # builds a lidar occupancy grid from known simulator poses
│   ├── perception.py  # locates the jar using its ArUco marker
│   ├── physics.py  # implements Stretch manipulation primitives for the kitchen simulator
│   ├── pipeline.py  # runs a request through planning and execution
│   ├── planning.py  # builds PDDL problems and solves task plans
│   ├── preprocess.py  # captures RGB-D views and maps vision observations
│   ├── recognition_data.py  # renders labeled training views of the three course objects
│   ├── rooms.py  # finds room boundaries and labels rooms from observed cues
│   ├── ros_bridge.py  # runs individual skills on a course ROS simulator
│   ├── ros_runtime.py  # connects those skills to ROS sensors and actions
│   ├── rviz_input.py  # receives typed commands and confirmations from RViz
│   ├── saved_map.py  # loads occupancy grids and restores saved survey data
│   ├── semantic_map.py  # uses depth to locate and track detections in 3D
│   ├── sink.py  # jar placement and retrieval at the sink
│   ├── surface_cloud.py  # fuses RGB-D views and labels into a 3D surface cloud
│   ├── survey_display.py  # publishes a saved survey to RViz
│   ├── survey_world.py  # builds a symbolic planning world from a survey
│   ├── translate.py  # runs local request translation and PDDL planning
│   ├── vision.py  # runs YOLOv8 detection and SegFormer segmentation
│   ├── voice.py  # manages commands and confirmation from the Atom or RViz
│   └── voice_speech.py  # local Whisper transcription and Piper speech synthesis
├── pliny_launch/
│   ├── __init__.py  # locates the PLINY checkout for the ROS launcher
│   └── export_map.py  # exports completed surveys and resolves their scene XML
├── src/
│   ├── event_panel.cpp  # implements the RViz event log, typed commands, and Yes/No controls
│   └── event_panel.hpp  # declares the RViz panel class
├── tools/
│   ├── fetch_vision_weights.py  # downloads pinned YOLOv8n and SegFormer weights
│   ├── receive_atom.py  # provides a USB bridge for Atom recordings and playback
│   ├── setup_local_llm.sh  # installs Qwen weights and the llama.cpp runtime
│   ├── setup_speech.sh  # installs local Whisper and Piper models and runtimes
│   ├── setup_vision.sh  # installs the vision environment and downloads model weights
│   └── train_recognition.py  # fine-tunes YOLOv8n on the three course objects
├── .gitignore  # local files and generated outputs excluded from Git
├── CMakeLists.txt  # builds the RViz panel and installs the ROS package
├── Makefile  # runs the voice, typed-command, and exploration demos
├── package.xml  # declares ROS package metadata and dependencies
└── plugins.xml  # registers the PLINY event panel with RViz
```
