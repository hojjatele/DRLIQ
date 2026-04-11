"""
Utility functions for DRLIQ Implementation
"""

import numpy as np
from scipy import special

def calculate_distance(pos1, pos2):
    """Calculate Euclidean distance"""
    return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

def calculate_relative_velocity(vel1, vel2):
    """Calculate relative velocity"""
    return np.sqrt((vel1[0] - vel2[0])**2 + (vel1[1] - vel2[1])**2)