"""Shows the virtual table while the task runs: the camera picture, and the arm, towers and obstacles in 3D.

What the vision found is drawn over the table too: a cross per block, and a dashed circle per obstacle
(the circle no part of the arm may cross, which is larger than the obstacle itself).
"""
import math

import cv2
import matplotlib.pyplot as plt
import numpy as np

import robot_model
import settings

OBSTACLE_DRAWN_HEIGHT = 60
SECONDS_PER_FRAME = 0.001


class VirtualView:
    def __init__(self, table):
        self.table = table
        plt.ion()
        self.figure = plt.figure("Virtual robot", figsize=(15, 7))
        self.picture_axes = self.figure.add_subplot(1, 2, 1)
        self.axes = self.figure.add_subplot(1, 2, 2, projection="3d")
        self.found_blocks, self.found_obstacles = [], []
        self.cup_trail = []
        self.draw_table()

    def show_picture(self, image_bgr, block_positions, obstacles):
        self.picture_axes.clear()
        self.picture_axes.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        self.picture_axes.set_title("Virtual camera picture")
        self.picture_axes.axis("off")
        self.found_blocks, self.found_obstacles = block_positions, obstacles
        self.cup_trail = []
        self.draw_table()

    def draw_table(self):
        axes = self.axes
        axes.clear()
        mat = np.array(self.table.mat_corners + [self.table.mat_corners[0]])
        axes.plot(mat[:, 0], mat[:, 1], settings.TABLE_Z, color="green")
        for tower in self.table.towers:
            self._draw_box(tower.corners(), settings.TABLE_Z, tower.top_z(), "lightgrey")
        for x, y, radius in self.table.obstacles:
            angle, height = np.meshgrid(np.linspace(0, 2 * math.pi, 24), [settings.TABLE_Z, OBSTACLE_DRAWN_HEIGHT])
            axes.plot_surface(x + radius * np.cos(angle), y + radius * np.sin(angle), height, color="firebrick")
            angle, distance = np.meshgrid(np.linspace(0, 2 * math.pi, 24), [0, radius])
            axes.plot_surface(x + distance * np.cos(angle), y + distance * np.sin(angle),
                              np.full(angle.shape, OBSTACLE_DRAWN_HEIGHT), color="firebrick")
        for x, y in self.found_blocks:
            axes.scatter(x, y, settings.TABLE_Z, color="blue", marker="x", s=60)
        for x, y, radius in self.found_obstacles:
            keep_clear = radius + settings.ARM_HALF_WIDTH + settings.OBSTACLE_MARGIN
            angle = np.linspace(0, 2 * math.pi, 48)
            axes.plot(x + keep_clear * np.cos(angle), y + keep_clear * np.sin(angle), settings.TABLE_Z,
                      color="firebrick", linestyle="--")
        axes.plot(0, 0, 0, "k^", markersize=10)

        self.arm_line, = axes.plot([], [], [], "o-", color="black", linewidth=3)
        self.trail_line, = axes.plot([], [], [], color="orange")
        self.held_block_line, = axes.plot([], [], [], color="dimgrey", linewidth=2)
        axes.set_xlim(-500, 300)
        axes.set_ylim(-200, 600)
        axes.set_zlim(0, 500)
        axes.set_aspect("equal")
        axes.set_xlabel("X (mm)")
        axes.set_ylabel("Y (mm)")
        axes.set_title("Virtual table from above (crosses and dashed circles: what the vision found)")
        # Straight down from above, X to the right and Y up
        axes.view_init(elev=90, azim=-90)
        axes.set_zticks([])

    def draw_robot(self, q_deg, held_block_corners=None):
        points = np.vstack([[0, 0, 0], robot_model.arm_points(q_deg)])
        self.arm_line.set_data_3d(*points.T)
        self.cup_trail.append(points[-1])
        self.trail_line.set_data_3d(*np.array(self.cup_trail).T)
        if held_block_corners is None:
            self.held_block_line.set_data_3d([], [], [])
        else:
            outline = np.array(held_block_corners + [held_block_corners[0]])
            cup_tip_z = points[-1][2]
            self.held_block_line.set_data_3d(outline[:, 0], outline[:, 1],
                                             np.full(len(outline), cup_tip_z - settings.BLOCK_HEIGHT / 2))
        plt.pause(SECONDS_PER_FRAME)

    def keep_open(self):
        plt.ioff()
        plt.show()

    def _draw_box(self, corners, bottom_z, top_z, colour):
        x, y = np.array(corners + [corners[0]]).T
        sides_x, sides_y = np.array([x, x]), np.array([y, y])
        sides_z = np.array([[bottom_z] * len(x), [top_z] * len(x)])
        self.axes.plot_surface(sides_x, sides_y, sides_z, color=colour, edgecolor="black", linewidth=0.5)
        # The top face as a 2x2 grid of its corners
        top_x = np.array([[x[0], x[1]], [x[3], x[2]]])
        top_y = np.array([[y[0], y[1]], [y[3], y[2]]])
        self.axes.plot_surface(top_x, top_y, np.full((2, 2), top_z), color=colour)
