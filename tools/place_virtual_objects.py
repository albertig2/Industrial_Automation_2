"""Place blocks and obstacles on the virtual table yourself, then run the whole task on it.

The table is seen from above, like in the virtual view: X to the right, Y up, the robot's base at (0, 0).
  Left click     a block; on a block, one more block on top of it (a tower)
  Right click    an obstacle
  Scroll         make the obstacle under the mouse bigger or smaller
  R              turn the block under the mouse by 15 degrees
  D or Delete    remove the obstacle under the mouse, or the top block of the tower under it
  Enter          save the table to parameters.json and run main.py on it with the virtual robot
  Esc            close without running

It starts from the table in parameters.json. A block the robot can't pick up is drawn red: off the
mat, out of reach (at pick height or at travel height), too close to the base, on the stack spot,
or with an obstacle in the arm's way. The task leaves red blocks where they are and stacks the rest.

Run:  uv run python place_virtual_objects.py
"""
import json
import math
import re
import runpy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.path import Path as Outline
import numpy as np

PICK_AND_PLACE_FOLDER = Path(__file__).resolve().parent.parent / "pick_and_place"
sys.path.insert(0, str(PICK_AND_PLACE_FOLDER))
import robot_model    # noqa: E402
import settings       # noqa: E402
import task           # noqa: E402
import trajectory     # noqa: E402
import virtual_table  # noqa: E402

NEW_OBSTACLE_RADIUS = 20
RADIUS_STEP = 5
TURN_STEP = 15

# R and Backspace are matplotlib shortcuts (reset the view, go back), which would get in the way here
plt.rcParams["keymap.home"] = [key for key in plt.rcParams["keymap.home"] if key != "r"]
plt.rcParams["keymap.back"] = [key for key in plt.rcParams["keymap.back"] if key != "backspace"]


class TableEditor:
    def __init__(self):
        self.towers = [list(tower) for tower in settings.VIRTUAL_TOWERS]
        self.obstacles = [list(obstacle) for obstacle in settings.VIRTUAL_OBSTACLES]
        self.start_the_task = False
        self.figure, self.axes = plt.subplots(figsize=(9, 9))
        self.figure.canvas.manager.set_window_title("Place blocks and obstacles")
        self.figure.canvas.mpl_connect("button_press_event", self.on_click)
        self.figure.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.figure.canvas.mpl_connect("key_press_event", self.on_key)
        self.draw()

    def blocks_placed(self):
        return sum(blocks for _, _, blocks, _ in self.towers)

    def tower_under(self, x, y):
        for tower in self.towers:
            if math.hypot(x - tower[0], y - tower[1]) < settings.BLOCK_WIDTH / 2:
                return tower
        return None

    def obstacle_under(self, x, y):
        for obstacle in self.obstacles:
            if math.hypot(x - obstacle[0], y - obstacle[1]) < max(obstacle[2], 10):
                return obstacle
        return None

    def robot_can_pick(self, x, y, angle=0):
        if task.is_on_the_stack(x, y) or not self.camera_can_see(x, y, angle):
            return False
        # The travel height grows with number_of_blocks, so a far block can be in reach only down low
        for z in (settings.PICK_HEIGHT, settings.TRAVEL_Z):
            q, _ = robot_model.find_safe_joint_angles(x, y, z, attempts=5)
            if q is None:
                return False
        return trajectory.cup_position_is_clear(x, y, self.obstacles)

    @staticmethod
    def camera_can_see(x, y, angle):
        """The vision ignores anything touching the edge of the mat, so the whole block must be on it."""
        return Outline(virtual_table.MAT_CORNERS).contains_points(virtual_table.square_corners(x, y, angle)).all()

    def on_click(self, event):
        if event.inaxes is not self.axes:
            return
        x, y = event.xdata, event.ydata
        if event.button == 1:
            tower = self.tower_under(x, y)
            if tower:
                tower[2] += 1
            else:
                self.towers.append([round(x), round(y), 1, 0])
        elif event.button == 3:
            self.obstacles.append([round(x), round(y), NEW_OBSTACLE_RADIUS])
        self.draw()

    def on_scroll(self, event):
        obstacle = self.obstacle_under(event.xdata, event.ydata) if event.inaxes is self.axes else None
        if obstacle:
            change = RADIUS_STEP if event.button == "up" else -RADIUS_STEP
            obstacle[2] = max(obstacle[2] + change, RADIUS_STEP)
            self.draw()

    def on_key(self, event):
        over_table = event.inaxes is self.axes
        if event.key == "r" and over_table:
            tower = self.tower_under(event.xdata, event.ydata)
            if tower:
                tower[3] = (tower[3] + TURN_STEP) % 90
        elif event.key in ("d", "delete", "backspace") and over_table:
            obstacle = self.obstacle_under(event.xdata, event.ydata)
            tower = self.tower_under(event.xdata, event.ydata)
            if obstacle:
                self.obstacles.remove(obstacle)
            elif tower:
                tower[2] -= 1
                if tower[2] == 0:
                    self.towers.remove(tower)
        elif event.key == "enter" and self.blocks_placed() == settings.NUMBER_OF_BLOCKS:
            self.start_the_task = True
            plt.close(self.figure)
            return
        elif event.key == "escape":
            plt.close(self.figure)
            return
        self.draw()

    def draw(self):
        axes = self.axes
        axes.clear()
        mat = np.array(virtual_table.MAT_CORNERS + [virtual_table.MAT_CORNERS[0]])
        axes.fill(mat[:, 0], mat[:, 1], color=np.array(virtual_table.MAT_GREEN_BGR[::-1]) / 255)
        axes.add_patch(plt.Circle((0, 0), settings.MIN_CUP_RADIUS, color="grey", alpha=0.3))
        axes.plot(0, 0, "k^", markersize=12)
        axes.plot(*settings.STACK_POSITION_XY, "yx", markersize=14, markeredgewidth=3)
        axes.annotate("stack", settings.STACK_POSITION_XY, textcoords="offset points", xytext=(8, 8), color="yellow")

        for x, y, radius in self.obstacles:
            axes.add_patch(plt.Circle((x, y), radius, color="firebrick"))
            keep_clear = radius + settings.ARM_HALF_WIDTH + settings.OBSTACLE_MARGIN
            axes.add_patch(plt.Circle((x, y), keep_clear, fill=False, color="firebrick", linestyle="--"))
        for x, y, blocks, angle in self.towers:
            colour = "white" if self.robot_can_pick(x, y, angle) else "red"
            axes.add_patch(plt.Polygon(virtual_table.square_corners(x, y, angle), facecolor=colour, edgecolor="black"))
            if blocks > 1:
                axes.text(x, y, str(blocks), ha="center", va="center", fontweight="bold")

        axes.set_xlim(-500, 300)
        axes.set_ylim(-200, 600)
        axes.set_aspect("equal")
        axes.grid(True, alpha=0.3)
        axes.set_xlabel("X (mm)")
        axes.set_ylabel("Y (mm)")
        if self.blocks_placed() == settings.NUMBER_OF_BLOCKS:
            next_step = "Enter: run the task   Esc: close"
        else:
            next_step = f"Place exactly {settings.NUMBER_OF_BLOCKS} blocks (number_of_blocks in parameters.json) to run"
        axes.set_title(f"Blocks placed: {self.blocks_placed()} of {settings.NUMBER_OF_BLOCKS}\n"
                       "Left click: block   Right click: obstacle   Scroll: obstacle size   "
                       "R: turn block   D: remove\n" + next_step, fontsize=9)
        self.figure.canvas.draw_idle()


def save_to_parameters_file(towers, obstacles):
    # Only the two lines change, so the rest of parameters.json keeps its layout
    text = settings.PARAMETERS_FILE.read_text(encoding="utf-8")
    text = re.sub(r'"towers": \[.*\]', '"towers": ' + json.dumps(towers), text)
    text = re.sub(r'"obstacles": \[.*\]', '"obstacles": ' + json.dumps(obstacles), text)
    json.loads(text)
    settings.PARAMETERS_FILE.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    editor = TableEditor()
    plt.show()
    if editor.start_the_task:
        save_to_parameters_file(editor.towers, editor.obstacles)
        settings.USE_VIRTUAL_ROBOT = True
        settings.VIRTUAL_TOWERS = editor.towers
        settings.VIRTUAL_OBSTACLES = editor.obstacles
        runpy.run_path(str(PICK_AND_PLACE_FOLDER / "main.py"), run_name="__main__")
