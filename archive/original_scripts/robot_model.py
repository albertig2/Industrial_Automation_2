"""Dobot Magician E6 model and safe workspace, using Peter Corke's Robotics Toolbox.

Python version of matlab/model.m and matlab/limites_seguros.m.
Units: mm and radians (the toolbox works in radians).
Run it directly to plot the robot at q = 0 and the workspace.
"""
import numpy as np
import matplotlib.pyplot as plt
import roboticstoolbox as rtb
from spatialmath import SE3

# ---- Dimensions (mm) ----
L1, L2, L3, L4, L5, L6 = 167, 86, 189, 160, 101, 65
LG = 70                      # measured: flange face to end of suction cup (mm)


def model():
    """Return the E6 as a modified-DH robot with the gripper as tool."""
    h = np.pi / 2
    links = [
        rtb.RevoluteMDH(d=L1, a=0,  alpha=0,  offset=0,  qlim=np.radians([-360, 360])),
        rtb.RevoluteMDH(d=L2, a=0,  alpha=h,  offset=h,  qlim=np.radians([-135, 135])),
        rtb.RevoluteMDH(d=0,  a=L3, alpha=0,  offset=0,  qlim=np.radians([-154, 154])),
        rtb.RevoluteMDH(d=0,  a=L4, alpha=0,  offset=-h, qlim=np.radians([-160, 160])),
        rtb.RevoluteMDH(d=L5, a=0,  alpha=-h, offset=0,  qlim=np.radians([-173, 173])),
        rtb.RevoluteMDH(d=L6, a=0,  alpha=h,  offset=0,  qlim=np.radians([-360, 360])),
    ]
    return rtb.DHRobot(links, name="E6", tool=SE3.Tz(LG))


# ---- Safety limits (PLACEHOLDERS: measure in the lab) ----
QLIM_SAFE = np.radians([[-180, 180], [-90, 90], [-140, 140],
                        [-140, 140], [-150, 150], [-180, 180]])
Z_TABLE = 6                  # top of the mat in robot base frame (mm), same as safety.py
MARGIN_Z = 20                # clearance above the mat (mm)
R_MIN = 100                  # keep-out radius around the base axis (mm)
R_MAX = 480                  # max tip distance from the shoulder (mm)
SHOULDER = np.array([0, 0, L1])
AREA_X = (-250, 150)         # task area on the table (mm)
AREA_Y = (180, 450)
Z_MAX = 350                  # highest tip position needed for the task (mm)


def points(robot, q):
    """7x3 array: origins of frames 1-6 and the gripper tip (mm)."""
    frames = robot.fkine_all(q)              # base frame + one frame per link
    P = np.array([T.t for T in frames])[1:7]
    tip = robot.fkine(q).t                   # includes the tool
    return np.vstack([P, tip])


def is_safe(P):
    """Check one pose given by its points (see points())."""
    S = np.vstack([P, (P[:-1] + P[1:]) / 2])          # origins + midpoints
    above = np.all(S[:, 2] >= Z_TABLE + MARGIN_Z)
    clear_base = np.all(np.hypot(P[4:, 0], P[4:, 1]) >= R_MIN)
    within = np.linalg.norm(P[6] - SHOULDER) <= R_MAX
    return above and clear_base and within


def in_task_area(p):
    return (AREA_X[0] <= p[0] <= AREA_X[1] and AREA_Y[0] <= p[1] <= AREA_Y[1]
        and p[2] <= Z_MAX)


def sample_workspace(robot, n=20000, seed=1):
    """Random joint angles within QLIM_SAFE. Returns tip positions and masks."""
    rng = np.random.default_rng(seed)
    lo, hi = QLIM_SAFE[:, 0], QLIM_SAFE[:, 1]
    reach = np.zeros((n, 3))
    safe = np.zeros(n, bool)
    task = np.zeros(n, bool)
    for k in range(n):
        q = lo + rng.random(6) * (hi - lo)
        P = points(robot, q)
        reach[k] = P[6]
        safe[k] = is_safe(P)
        task[k] = safe[k] and in_task_area(P[6])
    return reach, safe, task


def plot_workspace(reach, safe, task):
    fig = plt.figure(figsize=(15, 5))
    sets = [(np.ones(len(reach), bool), 1, "0.75", "Reachable"),
            (safe, 1, "b", "Safe"), (task, 4, "g", "Task area")]

    ax = fig.add_subplot(1, 3, 1, projection="3d")
    for mask, size, color, label in sets:
        ax.scatter(*reach[mask].T, s=size, c=color, label=label, depthshade=False)
    ax.view_init(elev=25, azim=35)
    ax.set_title("3D view")
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
    ax.set_box_aspect((1, 1, 1))
    ax.legend(loc="upper left", markerscale=6)

    # flat views keep the drawing order: grey, then blue, then green on top
    for i, (title, a, b, xl, yl) in enumerate([("Top view (X-Y)", 0, 1, "X (mm)", "Y (mm)"),
                                               ("Side view (Y-Z)", 1, 2, "Y (mm)", "Z (mm)")]):
        ax = fig.add_subplot(1, 3, i + 2)
        for mask, size, color, label in sets:
            ax.scatter(reach[mask, a], reach[mask, b], s=size, c=color, label=label)
        ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_aspect("equal"); ax.grid(True)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    R6 = model()
    print(R6)
    q0 = np.zeros(6)
    print("Tip pose at q = 0:\n", R6.fkine(q0))

    reach, safe, task = sample_workspace(R6)
    print(f"safe: {safe.sum()}, in task area: {task.sum()} of {len(reach)}")
    plot_workspace(reach, safe, task)

    R6.plot(q0, backend="pyplot", block=False)   # robot at q = 0
    R6.teach(q0)                                # sliders to move the joints
    plt.show()
