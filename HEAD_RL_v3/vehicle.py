import numpy as np
from config import VEHICLE_CONFIG, SIMULATION_AREA

class Vehicle:
    def __init__(self, vid: int, position=None):
        self.id       = vid
        self.position = list(position) if position is not None else [
            np.random.uniform(0, SIMULATION_AREA['width']),
            np.random.uniform(0, SIMULATION_AREA['height'])
        ]
        speed = np.random.uniform(VEHICLE_CONFIG['min_speed'],
                                  VEHICLE_CONFIG['max_speed'])
        angle = np.random.uniform(0, 2 * np.pi)
        self.velocity  = [speed * np.cos(angle), speed * np.sin(angle)]
        self.neighbors = []

    def update_position(self, dt: float = 0.1):
        W = SIMULATION_AREA['width']
        H = SIMULATION_AREA['height']
        self.position[0] += self.velocity[0] * dt
        self.position[1] += self.velocity[1] * dt
        if self.position[0] < 0 or self.position[0] > W:
            self.velocity[0] *= -1
            self.position[0]  = float(np.clip(self.position[0], 0, W))
        if self.position[1] < 0 or self.position[1] > H:
            self.velocity[1] *= -1
            self.position[1]  = float(np.clip(self.position[1], 0, H))

    def is_in_range(self, other) -> bool:
        if other.id == self.id:
            return False
        R = VEHICLE_CONFIG['communication_radius']
        dx = self.position[0] - other.position[0]
        dy = self.position[1] - other.position[1]
        return (dx*dx + dy*dy) <= R*R

    def distance_to(self, other) -> float:
        dx = self.position[0] - other.position[0]
        dy = self.position[1] - other.position[1]
        return float(np.sqrt(dx*dx + dy*dy))
