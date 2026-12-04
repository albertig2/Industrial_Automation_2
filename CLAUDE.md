# Pick and place with the Dobot Magician E6

ITBA Automación Industrial final exam. The robot finds blocks with a camera and stacks them at a fixed
position, using Python with Peter Corke's Robotics Toolbox and Machine Vision Toolbox. The exam text is
in `Documentación/Examen Final Diciembre 2026.pdf`.

## Structure

- `pick_and_place/` is the program itself. Run it with `py main.py`: it does the whole task without asking anything.
  - `main.py` is only the logical flow of the task, read from top to bottom. It defines no functions; it calls
    the modules below.
  - `task.py` plans the task as a list of (action, value) steps, checks it, and runs it.
  - `trajectory.py` plans paths (straight up, straight across, straight down), checks every point of them with the
    robot model, and follows them with straight-line moves.
  - `robot_model.py` has the DH model of the arm, the safety rules and the inverse kinematics.
  - `robot_interface.py` is the only module that sends commands to the robot.
  - `vision.py`, `camera.py`, `coordinates.py` and `block_alignment.py` find the blocks, turn pixels into robot
    millimetres, and work out how much to turn each block so the stack ends up square.
  - `virtual_table.py` is a made-up table and robot for testing without the lab, and `virtual_view.py` shows them
    (camera picture, arm, towers, obstacles) while the task runs.
  - `settings.py` holds the fixed values (robot, tool, table, safety limits). `parameters.json` holds the task
    parameters, which are changed without touching the code.
- `hanoi/` solves the Tower of Hanoi with three square plates (30, 40 and 50 mm wide, 10 mm tall), reusing the
  `pick_and_place/` modules. `place_pins.py` sets the three pins by clicking them on a camera picture and saves
  them to `pins.json`. `main.py` takes a picture of the plates spread on the mat, recognises each one by its size,
  stacks them squarely on pin 1, and then moves the tower to pin 3. `virtual_hanoi.py` is its virtual table, used
  when `"use_virtual_robot"` is `true`.
- `calibration/` has the camera calibration scripts, which write `calibration.json`. `calibrate_camera.py` is the
  original, where the points are jogged to and typed in; `calibrate_camera_2_0.py` lets the robot show the points.
  Keep both.
- `tools/` has small scripts for testing one part on its own (suction, a single path, clicked points, the workspace), and `place_virtual_objects.py` to set up the virtual table by clicking.
- `matlab/` has the MATLAB model and workspace (Part 1).
- `Documentación/` has the manuals and the project documentation. Only update
  `documentation_source/project_documentation.html` (or the PDF) when asked to.
- `archive/` has old scripts kept for reference. Don't change or use them.

New code goes in the module it belongs to. A new module only when the code doesn't fit any of them.

## How the code should read

- Names say what a thing is or does, with units where it helps, so most comments aren't needed. For example
  `MIN_WRIST_RADIUS`, `CLEARANCE_ABOVE_STACK`, `find_safe_joint_angles`, `is_holding_block`.
- The structure and logical flow should be easy to follow: short functions, one job each, and no cleverness that
  needs explaining. Prefer the simplest version that does the job.
- Comments are written like a person explaining something to a classmate: plain sentences, no fancy formatting
  (no banners, boxes, ALL CAPS labels or decorative lines). Only add one where the code would otherwise be unclear,
  usually to say *why* something is done. Don't repeat what the name or the line already says.
- Docstrings follow the same rule: one plain sentence, or none if the name says it all.
- Units are mm, degrees and seconds throughout. Robot poses are flange poses with the cup pointing down.

## Safety

- Every pose of every move is checked with `robot_model.broken_safety_rules` before the robot moves. Keep it that way
  for any new motion.
- The cup must stay at least `MIN_CUP_RADIUS` (210 mm) from the base axis; this was measured on the real robot.
- `"use_virtual_robot"` in `parameters.json` chooses the robot. With `true`, `virtual_table.py` draws a made-up
  table as the camera picture and a virtual robot moves the blocks in it, so the whole program can be tested
  without the lab. With `false`, running `main.py` moves the real robot.

## Git

- Work on a branch (`dev`, `RnD`), not on `main`. Don't commit `.idea/` or `__pycache__/`.
