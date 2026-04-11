"""
Configuration file for DRLIQ Implementation
Corrected parameters based on the paper
"""

import numpy as np

# =============================================================================
# Simulation Parameters
# =============================================================================
SIMULATION_AREA = {
    'width': 1000,      # meters (smaller for better connectivity)
    'height': 1000,     # meters
}

# Vehicle Parameters
VEHICLE_CONFIG = {
    'num_vehicles': 30,           # Reduced for better connectivity
    'min_speed': 5,               # m/s (18 km/h)
    'max_speed': 15,              # m/s (54 km/h)
    'communication_radius': 250,  # meters (increased for connectivity)
}

# Communication Parameters
COMM_CONFIG = {
    'bandwidth': 10e6,            # 10 MHz
    'transmit_power': 0.5,        # Watts (increased)
    'antenna_gain_tx': 2.0,       # dBi
    'antenna_gain_rx': 2.0,       # dBi
    'frequency': 5.9e9,           # 5.9 GHz (DSRC)
    'noise_power': 1e-10,         # Watts
    'speed_of_light': 3e8,
    'packet_size': 1024,          # bytes
}

COMM_CONFIG['wavelength'] = COMM_CONFIG['speed_of_light'] / COMM_CONFIG['frequency']

# =============================================================================
# DRL Parameters
# =============================================================================
DRL_CONFIG = {
    'state_dim': 4,
    'hidden_layers': [256, 256, 128],
    'learning_rate': 0.0005,
    'gamma': 0.99,
    'epsilon_start': 1.0,
    'epsilon_end': 0.05,
    'epsilon_decay': 0.998,
    'batch_size': 128,
    'memory_size': 50000,
    'target_update_freq': 5,
    'tau': 0.005,
}

# =============================================================================
# QoS Target Values
# =============================================================================
QOS_TARGETS = {
    'P_target': 0.1,
    'L_target': 0.3,
    'R_target': 5e6,
    'Pe_target': 0.01,
}

# =============================================================================
# Training Parameters
# =============================================================================
TRAINING_CONFIG = {
    'num_episodes': 1000,
    'max_steps_per_episode': 100,
}