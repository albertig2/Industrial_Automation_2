import numpy as np

H = np.pi / 2
#        d    a    alpha  offset      (modified DH, mm and rad)
DH = [(167,   0,    0,    0),
      ( 86,   0,    H,    H),
      (  0, 189,    0,    0),
      (  0, 160,    0,   -H),
      (101,   0,   -H,    0),
      ( 65,   0,    H,    0)]
TOOL = 70          # measured: flange face to end of suction cup (mm)

# Safety limits (placeholders), same as in matlab/limites_seguros.m
Q_MIN = np.array([-180, -90, -140, -140, -150, -180])   # degrees
Q_MAX = -Q_MIN
Z_TABLE = 6        # top of the mat in robot base frame (mm): cup touches it at flange Z = 76
MARGIN_Z = 20      # clearance between the arm (joints, links) and the mat (mm)
TIP_MARGIN = 0     # how close the suction cup tip may get to the mat (mm): 0 = it may touch
Z_MAX = 350        # highest tip position needed for the task (mm)
R_MIN, R_MAX = 100, 480
SHOULDER = np.array([0, 0, 167])


def link_matrix(q, d, a, alpha):
    c, s = np.cos(q), np.sin(q)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([[c,      -s,      0,   a],
                     [s * ca,  c * ca, -sa, -sa * d],
                     [s * sa,  c * sa,  ca,  ca * d],
                     [0,       0,       0,   1]])


def positions(q_deg):
    """Return a 7x3 array: frames 1-6 and the gripper tip (mm)."""
    T = np.eye(4)
    P = []
    for q, (d, a, alpha, offset) in zip(np.radians(q_deg), DH):
        T = T @ link_matrix(q + offset, d, a, alpha)
        P.append(T[:3, 3])
    P.append((T @ [0, 0, TOOL, 1])[:3])
    return np.array(P)


def check_pose(q_deg):
    """Return a list of broken rules. An empty list means the pose passed."""
    q_deg = np.asarray(q_deg, dtype=float)
    P = positions(q_deg)
    arm = np.vstack([P[:6], (P[:-1] + P[1:]) / 2])  # joint origins + link midpoints
    errors = []
    if np.any(q_deg < Q_MIN) or np.any(q_deg > Q_MAX):
        errors.append("joint limit")
    if np.any(arm[:, 2] < Z_TABLE + MARGIN_Z):
        errors.append("arm too close to table")
    if P[6, 2] < Z_TABLE + TIP_MARGIN:
        errors.append("suction cup too close to table")
    if P[6, 2] > Z_MAX:
        errors.append("above z_max")
    if np.any(np.hypot(P[4:, 0], P[4:, 1]) < R_MIN):
        errors.append("inside base cylinder")
    if np.linalg.norm(P[6] - SHOULDER) > R_MAX:
        errors.append("beyond r_max")
    return errors


def check_path(path_deg):
    """Check every point of a trajectory before sending any of it."""
    for k, q in enumerate(path_deg):
        errors = check_pose(q)
        if errors:
            raise ValueError(f"Unsafe point {k}: {errors}")
