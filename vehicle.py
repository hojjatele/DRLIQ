"""
vehicle.py - کلاس خودرو با آمار کامل بسته
"""
import numpy as np
from config import SIMULATION_AREA, VEHICLE_CONFIG


class Vehicle:
    def __init__(self, vehicle_id, position=None, velocity=None):
        self.id = vehicle_id

        # موقعیت اولیه
        if position is None:
            self.position = np.array([
                np.random.uniform(0, SIMULATION_AREA['width']),
                np.random.uniform(0, SIMULATION_AREA['height'])
            ], dtype=np.float32)
        else:
            self.position = np.array(position, dtype=np.float32)

        # سرعت اولیه
        if velocity is None:
            speed = np.random.uniform(VEHICLE_CONFIG['min_speed'],
                                      VEHICLE_CONFIG['max_speed'])
            angle = np.random.uniform(0, 2 * np.pi)
            self.velocity = np.array([speed * np.cos(angle),
                                      speed * np.sin(angle)], dtype=np.float32)
        else:
            self.velocity = np.array(velocity, dtype=np.float32)

        self.comm_radius = VEHICLE_CONFIG['communication_radius']
        self.neighbors = []

        # صف داده برای محاسبه L_ij
        self.data_queue = []
        self.max_queue_size = 100

        # آمار بسته (برای PDR واقعی)
        self.packets_sent = 0
        self.packets_received = 0
        self.packets_dropped = 0

    # ------------------------------------------------------------------
    def update_position(self, dt=0.1):
        self.position += self.velocity * dt
        # Wrap-around
        self.position[0] %= SIMULATION_AREA['width']
        self.position[1] %= SIMULATION_AREA['height']
        # تغییر تصادفی جهت (5%)
        if np.random.random() < 0.05:
            speed = np.linalg.norm(self.velocity)
            angle = np.arctan2(self.velocity[1], self.velocity[0])
            angle += np.random.uniform(-0.3, 0.3)
            self.velocity = np.array([speed * np.cos(angle),
                                      speed * np.sin(angle)], dtype=np.float32)

    def get_distance_to(self, other):
        return float(np.linalg.norm(self.position - other.position))

    def get_relative_velocity(self, other):
        return float(np.linalg.norm(self.velocity - other.velocity))

    def is_in_range(self, other):
        return self.get_distance_to(other) <= self.comm_radius

    def get_queue_load(self):
        return len(self.data_queue) / self.max_queue_size
