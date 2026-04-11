"""
Network Metrics Calculation for DRLIQ
Corrected implementation based on paper equations
"""

import numpy as np
from scipy import special
from utils import calculate_distance, calculate_relative_velocity
from config import COMM_CONFIG, VEHICLE_CONFIG

class MetricsCalculator:
    """Calculate the four key metrics for DRLIQ"""

    def __init__(self):
        self.B = COMM_CONFIG['bandwidth']
        self.P_tx = COMM_CONFIG['transmit_power']
        self.G_tx = COMM_CONFIG['antenna_gain_tx']
        self.G_rx = COMM_CONFIG['antenna_gain_rx']
        self.wavelength = COMM_CONFIG['wavelength']
        self.N0 = COMM_CONFIG['noise_power']
        self.packet_size = COMM_CONFIG['packet_size']

    def calculate_snr(self, distance):
        """Calculate Signal-to-Noise Ratio"""
        if distance < 1:
            distance = 1

        # Free space path loss
        path_loss = (self.wavelength / (4 * np.pi * distance)) ** 2

        # Received power
        P_rx = self.P_tx * self.G_tx * self.G_rx * path_loss

        # SNR
        snr = P_rx / self.N0

        return max(snr, 1e-10)

    def calculate_interruption_probability(self, vehicle_i, vehicle_j):
        """
        Calculate P_ij - Communication interruption probability
        Based on distance and relative velocity
        """
        distance = calculate_distance(vehicle_i.position, vehicle_j.position)
        rel_velocity = calculate_relative_velocity(vehicle_i.velocity, vehicle_j.velocity)
        R_comm = VEHICLE_CONFIG['communication_radius']

        if distance >= R_comm:
            return 1.0

        # Normalized distance factor
        dist_factor = distance / R_comm

        # Velocity factor
        max_rel_vel = 2 * VEHICLE_CONFIG['max_speed']
        vel_factor = rel_velocity / max_rel_vel if max_rel_vel > 0 else 0

        # Combined probability
        P_ij = 0.3 * dist_factor + 0.7 * dist_factor * vel_factor

        return np.clip(P_ij, 0, 0.95)

    def calculate_network_load(self, vehicle_i, vehicle_j):
        """Calculate L_ij - Network load"""
        # Queue-based load
        queue_load = vehicle_i.queue_length / max(vehicle_i.max_queue_size, 1)

        # Neighbor density load
        num_neighbors = len(vehicle_i.neighbors)
        density_load = min(num_neighbors / 10.0, 1.0)

        # Combined load
        L_ij = 0.6 * queue_load + 0.4 * density_load

        return np.clip(L_ij, 0, 1)

    def calculate_transmission_rate(self, vehicle_i, vehicle_j):
        """Calculate R'_ij - Transmission rate (bps)"""
        distance = calculate_distance(vehicle_i.position, vehicle_j.position)
        snr = self.calculate_snr(distance)

        # Shannon capacity
        R_ij = self.B * np.log2(1 + snr)

        return R_ij

    def calculate_error_rate(self, vehicle_i, vehicle_j):
        """Calculate Pe'_ij - Bit error rate"""
        distance = calculate_distance(vehicle_i.position, vehicle_j.position)
        snr = self.calculate_snr(distance)

        # BER for BPSK modulation
        Pe_ij = 0.5 * special.erfc(np.sqrt(snr))

        return np.clip(Pe_ij, 1e-10, 0.5)

    def calculate_delay(self, vehicle_i, vehicle_j):
        """Calculate transmission delay in seconds"""
        R_ij = self.calculate_transmission_rate(vehicle_i, vehicle_j)

        if R_ij <= 0:
            return 1.0  # Maximum delay

        # Transmission delay
        packet_bits = self.packet_size * 8
        tx_delay = packet_bits / R_ij

        # Propagation delay
        distance = calculate_distance(vehicle_i.position, vehicle_j.position)
        prop_delay = distance / COMM_CONFIG['speed_of_light']

        # Processing delay (fixed)
        proc_delay = 0.001  # 1 ms

        total_delay = tx_delay + prop_delay + proc_delay

        return total_delay

    def get_all_metrics(self, vehicle_i, vehicle_j):
        """Get all four metrics as normalized state vector"""
        P_ij = self.calculate_interruption_probability(vehicle_i, vehicle_j)
        L_ij = self.calculate_network_load(vehicle_i, vehicle_j)
        R_ij = self.calculate_transmission_rate(vehicle_i, vehicle_j)
        Pe_ij = self.calculate_error_rate(vehicle_i, vehicle_j)

        # Normalize transmission rate to [0, 1]
        R_max = self.B * np.log2(1 + 1e8)
        R_normalized = min(R_ij / R_max, 1.0)

        return np.array([P_ij, L_ij, R_normalized, Pe_ij], dtype=np.float32)