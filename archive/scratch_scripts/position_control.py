import matplotlib.pyplot as plt
import numpy as np

class Controller:
    def __init__(self, Kp, Kv):
        self.Kp = Kp
        self.Kv = Kv

    def compute(self, x, x_dot, xd, xd_dot, xd_dot_dot):            
            e, e_dot = xd - x, xd_dot - x_dot
            output = self.Kp * e + self.Kv * e_dot + xd_dot_dot
            return output