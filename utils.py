"""
utils.py - توابع کمکی
"""
import numpy as np
from scipy import special


def calculate_distance(pos1, pos2) -> float:
    return float(np.linalg.norm(np.array(pos1) - np.array(pos2)))


def calculate_relative_velocity(vel1, vel2) -> float:
    return float(np.linalg.norm(np.array(vel1) - np.array(vel2)))
