"""
VANET Environment for DRLIQ Algorithm - Corrected Version
"""

import numpy as np
from config import SIMULATION_AREA, VEHICLE_CONFIG, COMM_CONFIG, QOS_TARGETS, DRL_CONFIG
from metrics import MetricsCalculator
from utils import calculate_distance


class Vehicle:
    """Vehicle node in VANET"""

    def __init__(self, vehicle_id, position=None, velocity=None):
        self.id = vehicle_id

        if position is None:
            self.position = np.array([
                np.random.uniform(0, SIMULATION_AREA['width']),
                np.random.uniform(0, SIMULATION_AREA['height'])
            ], dtype=np.float32)
        else:
            self.position = np.array(position, dtype=np.float32)

        if velocity is None:
            speed = np.random.uniform(VEHICLE_CONFIG['min_speed'],
                                     VEHICLE_CONFIG['max_speed'])
            angle = np.random.uniform(0, 2 * np.pi)
            self.velocity = np.array([speed * np.cos(angle),
                                     speed * np.sin(angle)], dtype=np.float32)
        else:
            self.velocity = np.array(velocity, dtype=np.float32)

        self.comm_radius = VEHICLE_CONFIG['communication_radius']
        self.queue_length = np.random.randint(0, 20)
        self.max_queue_size = 100
        self.neighbors = []

    def update_position(self, dt=0.1):
        """Update vehicle position"""
        self.position += self.velocity * dt

        # Wrap around boundaries
        self.position[0] = self.position[0] % SIMULATION_AREA['width']
        self.position[1] = self.position[1] % SIMULATION_AREA['height']

        # Random direction change
        if np.random.random() < 0.05:
            speed = np.linalg.norm(self.velocity)
            angle = np.arctan2(self.velocity[1], self.velocity[0])
            angle += np.random.uniform(-0.3, 0.3)
            self.velocity = np.array([speed * np.cos(angle),
                                     speed * np.sin(angle)], dtype=np.float32)

    def is_neighbor(self, other_vehicle):
        """Check if another vehicle is within communication range"""
        if self.id == other_vehicle.id:
            return False
        distance = calculate_distance(self.position, other_vehicle.position)
        return distance <= self.comm_radius


class VANETEnvironment:
    """VANET Environment for DRL-based routing"""

    def __init__(self, num_vehicles=None):
        self.num_vehicles = num_vehicles or VEHICLE_CONFIG['num_vehicles']
        self.metrics_calculator = MetricsCalculator()

        self.max_neighbors = 15
        self.state_dim = DRL_CONFIG['state_dim']
        self.observation_dim = self.max_neighbors * self.state_dim
        self.action_dim = self.max_neighbors

        self.vehicles = []
        self.source = None
        self.destination = None
        self.current_node = None
        self.current_neighbors = []
        self.visited_nodes = set()

        self.step_count = 0
        self.max_steps = 30
        self.total_delay = 0
        self.total_hops = 0

    def reset(self):
        """Reset the environment"""
        # Create vehicles in a grid-like pattern for better connectivity
        self.vehicles = []
        grid_size = int(np.sqrt(self.num_vehicles)) + 1
        cell_width = SIMULATION_AREA['width'] / grid_size
        cell_height = SIMULATION_AREA['height'] / grid_size

        for i in range(self.num_vehicles):
            row = i // grid_size
            col = i % grid_size

            # Add randomness within cell
            pos_x = col * cell_width + np.random.uniform(0, cell_width * 0.8)
            pos_y = row * cell_height + np.random.uniform(0, cell_height * 0.8)

            vehicle = Vehicle(i, position=[pos_x, pos_y])
            self.vehicles.append(vehicle)

        self._update_all_neighbors()

        # Select source with good connectivity
        connected_vehicles = [v for v in self.vehicles if len(v.neighbors) >= 2]
        if not connected_vehicles:
            connected_vehicles = self.vehicles

        self.source = np.random.choice(connected_vehicles)

        # Select destination (not too close, not too far)
        valid_destinations = []
        for v in self.vehicles:
            if v.id != self.source.id:
                dist = calculate_distance(self.source.position, v.position)
                if VEHICLE_CONFIG['communication_radius'] < dist < SIMULATION_AREA['width'] * 0.7:
                    valid_destinations.append(v)

        if not valid_destinations:
            valid_destinations = [v for v in self.vehicles if v.id != self.source.id]

        self.destination = np.random.choice(valid_destinations)
        self.current_node = self.source
        self.visited_nodes = {self.source.id}

        self.step_count = 0
        self.total_delay = 0
        self.total_hops = 0

        return self._get_state()

    def _update_all_neighbors(self):
        """Update neighbor lists for all vehicles"""
        for vehicle in self.vehicles:
            vehicle.neighbors = [v for v in self.vehicles if vehicle.is_neighbor(v)]

    def _get_state(self):
        """Get current state as metrics vector"""
        # Filter neighbors (exclude visited nodes for better exploration)
        all_neighbors = self.current_node.neighbors
        unvisited_neighbors = [n for n in all_neighbors if n.id not in self.visited_nodes]

        # Prefer unvisited, but include visited if needed
        if len(unvisited_neighbors) >= 1:
            self.current_neighbors = unvisited_neighbors[:self.max_neighbors]
        else:
            self.current_neighbors = all_neighbors[:self.max_neighbors]

        # Sort neighbors by distance to destination
        self.current_neighbors.sort(
            key=lambda n: calculate_distance(n.position, self.destination.position)
        )

        state = np.zeros(self.observation_dim, dtype=np.float32)

        for i, neighbor in enumerate(self.current_neighbors):
            if i >= self.max_neighbors:
                break
            metrics = self.metrics_calculator.get_all_metrics(self.current_node, neighbor)

            # Add distance to destination as implicit info (encoded in metrics)
            dist_to_dest = calculate_distance(neighbor.position, self.destination.position)
            max_dist = np.sqrt(SIMULATION_AREA['width']**2 + SIMULATION_AREA['height']**2)
            progress = 1 - (dist_to_dest / max_dist)  # Higher is better

            # Modify state to include progress
            metrics[2] = 0.5 * metrics[2] + 0.5 * progress  # Blend with rate

            state[i * self.state_dim:(i + 1) * self.state_dim] = metrics

        return state

    def step(self, action):
        """Execute one routing step"""
        self.step_count += 1
        info = {'success': False, 'reason': 'ongoing', 'hops': 0, 'delay': 0}

        # Check valid action
        if len(self.current_neighbors) == 0:
            return self._get_state(), -5.0, True, {'success': False, 'reason': 'no_neighbors', 'hops': 0, 'delay': 0}

        if action >= len(self.current_neighbors):
            action = len(self.current_neighbors) - 1

        next_hop = self.current_neighbors[action]

        # Calculate metrics
        metrics = self.metrics_calculator.get_all_metrics(self.current_node, next_hop)
        P_ij, L_ij, R_normalized, Pe_ij = metrics

        # Calculate delay for this hop
        hop_delay = self.metrics_calculator.calculate_delay(self.current_node, next_hop)
        self.total_delay += hop_delay
        self.total_hops += 1

        # Check transmission success
        transmission_success = np.random.random() > P_ij * 0.3  # Reduced failure rate

        if not transmission_success:
            reward = -1.0
            done = self.step_count >= self.max_steps
            info = {'success': False, 'reason': 'tx_failed', 'hops': self.total_hops, 'delay': self.total_delay}
            return self._get_state(), reward, done, info

        # Move to next hop
        self.visited_nodes.add(next_hop.id)
        self.current_node = next_hop

        # Check if destination reached
        if self.current_node.id == self.destination.id:
            reward = 20.0 - 0.1 * self.total_hops  # Bonus minus hop penalty
            info = {'success': True, 'reason': 'delivered', 'hops': self.total_hops, 'delay': self.total_delay}
            return self._get_state(), reward, True, info

        # Check if destination is neighbor
        if self.destination in self.current_node.neighbors:
            reward = 5.0  # Close to destination
        else:
            # Reward based on progress
            old_dist = calculate_distance(self.source.position, self.destination.position)
            new_dist = calculate_distance(self.current_node.position, self.destination.position)
            progress = (old_dist - new_dist) / old_dist if old_dist > 0 else 0

            # QoS-based reward
            qos_reward = (np.exp(-P_ij) + np.exp(-L_ij) + R_normalized + np.exp(-Pe_ij)) / 4

            reward = 2.0 * progress + qos_reward - 0.1  # Small step penalty

        # Update positions
        for vehicle in self.vehicles:
            vehicle.update_position(dt=0.05)
        self._update_all_neighbors()

        done = self.step_count >= self.max_steps
        if done:
            reward -= 3.0  # Penalty for not reaching destination
            info = {'success': False, 'reason': 'timeout', 'hops': self.total_hops, 'delay': self.total_delay}

        return self._get_state(), reward, done, info

    def render(self):
        """Print current state"""
        print(f"Step: {self.step_count}, Current: {self.current_node.id}, "
              f"Dest: {self.destination.id}, Neighbors: {len(self.current_neighbors)}")