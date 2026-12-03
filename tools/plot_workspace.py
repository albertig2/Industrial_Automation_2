"""Part 1 in Python: draw the robot and its workspace (Python version of matlab/limites_seguros.m).

Random joint angles within the safe joint limits are tried; every cup position is
drawn grey (reachable), blue (passes every safety rule) or green (safe and inside
the task area).

Run:  py plot_workspace.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pick_and_place"))
import robot_model  # noqa: E402
import settings     # noqa: E402


def sample_workspace(samples=20000, seed=1):
    """Cup positions for random safe-range joint angles, with masks: safe, and safe in the task area."""
    random = np.random.default_rng(seed)
    low, high = np.array(settings.SAFE_JOINT_LIMITS).T
    cup_positions = np.zeros((samples, 3))
    safe = np.zeros(samples, bool)
    for k in range(samples):
        q = random.uniform(low, high)
        cup_positions[k] = robot_model.arm_points(q)[6]
        safe[k] = not robot_model.broken_safety_rules(q)
    in_area = np.array([robot_model.is_in_task_area(x, y) for x, y, _ in cup_positions])
    return cup_positions, safe, safe & in_area


def plot_workspace(cup_positions, safe, task):
    figure = plt.figure("Workspace", figsize=(15, 5))
    layers = [(np.ones(len(cup_positions), bool), 1, "0.75", "Reachable"),
              (safe, 1, "b", "Safe"), (task, 4, "g", "Safe, in task area")]

    axes = figure.add_subplot(1, 3, 1, projection="3d")
    for mask, size, color, label in layers:
        axes.scatter(*cup_positions[mask].T, s=size, c=color, label=label, depthshade=False)
    axes.set_title("3D view")
    axes.set_xlabel("X (mm)"); axes.set_ylabel("Y (mm)"); axes.set_zlabel("Z (mm)")
    axes.legend(loc="upper left", markerscale=6)

    for number, (title, a, b) in enumerate([("Top view (X-Y)", 0, 1), ("Side view (Y-Z)", 1, 2)], start=2):
        axes = figure.add_subplot(1, 3, number)
        for mask, size, color, label in layers:
            axes.scatter(cup_positions[mask, a], cup_positions[mask, b], s=size, c=color)
        axes.set_title(title)
        axes.set_xlabel("XYZ"[a] + " (mm)"); axes.set_ylabel("XYZ"[b] + " (mm)")
        axes.set_aspect("equal"); axes.grid(True)
    figure.tight_layout()
    return figure


if __name__ == "__main__":
    print(robot_model.ROBOT)
    cup_positions, safe, task = sample_workspace()
    print(f"safe: {safe.sum()}, safe in the task area: {task.sum()} of {len(cup_positions)}")
    plot_workspace(cup_positions, safe, task)
    robot_model.ROBOT.plot(np.radians(settings.REST_JOINT_ANGLES), backend="pyplot", block=False)
    plt.show()
