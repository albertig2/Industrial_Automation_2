import numpy as np


# Pairs of points, [pixels: (u,v), and coords [mm]: (x,y)]
pair_0 = ((548, 200),(55,350))
pair_1 = ((415,148),(-140, 425))
pair_2 = ((444,242),(-90, 284))
pair_3 = ((508, 274),(-1,243))

CALIBRATION_POINTS = [pair_0, pair_1, pair_2, pair_3]


def apply_transform(calibration_points):

    equation_rows = []
    measured_values = []

    for (pixel_u, pixel_v), (robot_x, robot_y) in calibration_points:
        # Row for the x equation
        equation_rows.append([pixel_u, pixel_v, 1.0, 0.0, 0.0, 0.0])
        measured_values.append(robot_x)
        # Row for the y equation
        equation_rows.append([0.0, 0.0, 0.0, pixel_u, pixel_v, 1.0])
        measured_values.append(robot_y)

    equation_matrix = np.array(equation_rows)
    measured_vector = np.array(measured_values)

    parameters, _, matrix_rank, _ = np.linalg.lstsq(
        equation_matrix, measured_vector, rcond=None
    )
    if matrix_rank < 6:
        raise ValueError("Points are collinear or duplicated; spread them out.")

    a11, a12, tx, a21, a22, ty = parameters
    transform_matrix = np.array([
        [a11, a12, tx],
        [a21, a22, ty],
        [0.0, 0.0, 1.0],
    ])
    return transform_matrix


def pixel_to_robot(transform_matrix, pixel_u, pixel_v):
    """Convert one pixel coordinate to robot coordinates in mm."""
    pixel_homogeneous = np.array([pixel_u, pixel_v, 1.0])
    robot_homogeneous = transform_matrix @ pixel_homogeneous
    return robot_homogeneous[0], robot_homogeneous[1]


def distance_mm(point_a, point_b):
    return float(np.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1]))


def print_calibration_report(transform_matrix, calibration_points):
    print("Transform matrix (pixels -> mm):")
    print(np.round(transform_matrix, 5))

    linear_part = transform_matrix[:2, :2]
    determinant = np.linalg.det(linear_part)
    scale_mm_per_pixel = np.sqrt(abs(determinant))
    print(f"\nApprox. scale: {scale_mm_per_pixel:.4f} mm/pixel")
    if determinant < 0:
        print("Determinant is negative: the y-axis flip was absorbed (expected for images).")

    print("\nError on calibration points:")
    for (pixel_u, pixel_v), measured_robot_point in calibration_points:
        predicted_robot_point = pixel_to_robot(transform_matrix, pixel_u, pixel_v)
        error = distance_mm(predicted_robot_point, measured_robot_point)
        print(f"  pixel ({pixel_u:6.1f}, {pixel_v:6.1f}) -> error {error:6.2f} mm")


if __name__ == "__main__":
    transform_matrix = apply_transform(CALIBRATION_POINTS)
    print_calibration_report(transform_matrix, CALIBRATION_POINTS)