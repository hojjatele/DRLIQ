"""
metrics.py — HEAD-RL v3
شامل EMA smoothing برای کاهش نویز معیارهای شبکه
"""
import numpy as np
from config import COMM_CONFIG, QOS_TARGETS, NOISE_CONFIG

class MetricsCalculator:

    _R_max = COMM_CONFIG['bandwidth']

    def __init__(self):
        self._cache    = {}   # (id_a, id_b) -> smoothed dict
        self._alpha    = NOISE_CONFIG['alpha']   # 0.35

    def reset_cache(self):
        self._cache = {}

    # ── path loss (free-space) ────────────────────────────────
    def _path_loss(self, dist: float) -> float:
        lam = COMM_CONFIG['wavelength']
        d   = max(dist, 1.0)
        return (lam / (4 * np.pi * d)) ** 2

    def _rx_power(self, dist: float) -> float:
        pl  = self._path_loss(dist)
        Pt  = COMM_CONFIG['transmit_power']
        Gt  = COMM_CONFIG['antenna_gain_tx']
        Gr  = COMM_CONFIG['antenna_gain_rx']
        return Pt * Gt * Gr * pl

    # ── raw metrics ───────────────────────────────────────────
    def _raw_interruption_probability(self, v1, v2) -> float:
        dist = v1.distance_to(v2)
        R    = 300  # communication_radius
        rel  = min(dist / R, 1.0)
        rv   = np.linalg.norm(np.array(v1.velocity) - np.array(v2.velocity))
        P    = 0.3 * rel + 0.2 * min(rv / 20.0, 1.0) + 0.1 * np.random.random()
        return float(np.clip(P, 0.0, 1.0))

    def _raw_network_load(self, v1, v2) -> float:
        n1 = max(len(v1.neighbors), 1)
        n2 = max(len(v2.neighbors), 1)
        L  = (n1 + n2) / 40.0 + 0.05 * np.random.random()
        return float(np.clip(L, 0.0, 1.0))

    def _raw_transmission_rate(self, v1, v2) -> float:
        dist  = v1.distance_to(v2)
        Pr    = self._rx_power(dist)
        N0    = COMM_CONFIG['noise_power']
        snr   = Pr / N0
        BW    = COMM_CONFIG['bandwidth']
        rate  = BW * np.log2(1 + snr)
        noise = np.random.normal(0, BW * 0.05)
        return float(np.clip(rate + noise, 0.0, BW))

    def _raw_error_rate(self, v1, v2) -> float:
        dist = v1.distance_to(v2)
        Pr   = self._rx_power(dist)
        N0   = COMM_CONFIG['noise_power']
        snr  = Pr / N0
        Pe   = 0.5 * np.exp(-snr / 2e8) + 0.02 * np.random.random()
        return float(np.clip(Pe, 0.0, 1.0))

    # ── EMA smoothing ─────────────────────────────────────────
    def get_all_metrics_smoothed(self, v1, v2) -> np.ndarray:
        """Returns smoothed array [P, L, R_norm, Pe, dummy] shape(5,)"""
        key = (min(v1.id, v2.id), max(v1.id, v2.id))

        P_raw  = self._raw_interruption_probability(v1, v2)
        L_raw  = self._raw_network_load(v1, v2)
        R_raw  = self._raw_transmission_rate(v1, v2)
        Pe_raw = self._raw_error_rate(v1, v2)
        R_norm = float(np.clip(R_raw / self._R_max, 0.0, 1.0))

        if key not in self._cache:
            self._cache[key] = {'P': P_raw, 'L': L_raw,
                                'R': R_norm, 'Pe': Pe_raw}
        else:
            a = self._alpha
            c = self._cache[key]
            c['P']  = a * P_raw  + (1-a) * c['P']
            c['L']  = a * L_raw  + (1-a) * c['L']
            c['R']  = a * R_norm + (1-a) * c['R']
            c['Pe'] = a * Pe_raw + (1-a) * c['Pe']

        c = self._cache[key]
        # 5 features: P, L, R_norm, Pe, combined_qos
        qos = 0.3*(1-c['P']) + 0.3*(1-c['L']) + 0.2*c['R'] + 0.2*(1-c['Pe'])
        return np.array([c['P'], c['L'], c['R'], c['Pe'], qos], dtype=np.float32)

    # ── individual getters (برای baselines) ───────────────────
    def calculate_interruption_probability(self, v1, v2) -> float:
        m = self.get_all_metrics_smoothed(v1, v2)
        return float(m[0])

    def calculate_network_load(self, v1, v2) -> float:
        m = self.get_all_metrics_smoothed(v1, v2)
        return float(m[1])

    def calculate_transmission_rate(self, v1, v2) -> float:
        m = self.get_all_metrics_smoothed(v1, v2)
        return float(m[2]) * self._R_max

    def calculate_error_rate(self, v1, v2) -> float:
        m = self.get_all_metrics_smoothed(v1, v2)
        return float(m[3])

    def calculate_delay(self, v1, v2) -> float:
        dist   = v1.distance_to(v2)
        Pr     = self._rx_power(dist)
        N0     = COMM_CONFIG['noise_power']
        snr    = Pr / N0
        BW     = COMM_CONFIG['bandwidth']
        rate   = max(BW * np.log2(1 + snr), 1e3)
        prop   = dist / 3e8
        trans  = COMM_CONFIG['packet_size'] / rate
        proc   = np.random.uniform(0.0001, 0.001)
        return float(prop + trans + proc)
