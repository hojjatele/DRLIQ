"""
metrics.py - محاسبه معیارهای شبکه مطابق فرمول‌های مقاله
ترکیب فرمول‌های دقیق نسخه فولدر با کلاس‌بندی نسخه روت
"""
import numpy as np
from fuzzy_module import compute_lqs
from scipy.special import erfc
from config import COMM_CONFIG, VEHICLE_CONFIG, QOS_TARGETS


class MetricsCalculator:
    """
    چهار معیار اصلی DRLIQ:
      P_ij  : احتمال قطع ارتباط  (فرمول 7)
      L_ij  : بار شبکه            (فرمول 8)
      R_ij  : نرخ انتقال داده     (فرمول 9)
      Pe_ij : نرخ خطای بیت        (فرمول 12)
    """

    def __init__(self):
        self.B = COMM_CONFIG['bandwidth']
        self.P_tx = COMM_CONFIG['transmit_power']
        self.G_tx = COMM_CONFIG['antenna_gain_tx']
        self.G_rx = COMM_CONFIG['antenna_gain_rx']
        self.wavelength = COMM_CONFIG['wavelength']
        self.N0 = COMM_CONFIG['noise_power']
        self.c = COMM_CONFIG['speed_of_light']
        self.pkt_size = COMM_CONFIG['packet_size']
        self.R_comm = VEHICLE_CONFIG['communication_radius']
        self.v_max = VEHICLE_CONFIG['max_speed']
        self._R_max = self.B * np.log2(1.0 + 1e8)

    # ------------------------------------------------------------------
    # فرمول (10-11): مدل تلفات مسیر چند‌جزئی
    # L_total = L_free × L_multi × L_obs × L_other
    # ------------------------------------------------------------------
    def _path_loss(self, distance: float) -> float:
        if distance < 1.0:
            distance = 1.0
        f = self.c / self.wavelength
        L_free = ((4 * np.pi * distance * f) / self.c) ** 2
        d_norm = min(distance / self.R_comm, 1.0)
        L_multi = 1.0 + 2.0 * d_norm
        L_obs = 1.0 + 1.0 * d_norm
        L_other = 1.2
        return L_free * L_multi * L_obs * L_other

    # ------------------------------------------------------------------
    def _snr(self, distance: float) -> float:
        pl = self._path_loss(distance)
        P_rx = self.P_tx * self.G_tx * self.G_rx / pl
        return max(P_rx / self.N0, 1e-12)

    # ------------------------------------------------------------------
    # فرمول (7): احتمال قطع ارتباط
    # P_ij = 1 − exp(−λ × T)   با  λ = (v_rel/R) × (d/R) × ε
    # ------------------------------------------------------------------
    def calculate_interruption_probability(self, vi, vj, T: float = 1.0) -> float:
        d = vi.get_distance_to(vj)
        v_rel = vi.get_relative_velocity(vj)
        if d >= self.R_comm:
            return 1.0
        lam = (v_rel / self.R_comm) * (d / self.R_comm)
        P_ij = 1.0 - np.exp(-lam * T)
        return float(np.clip(P_ij, 0.0, 1.0))

    # ------------------------------------------------------------------
    # فرمول (8): بار شبکه
    # L_ij = [(d_q + α·h) + (β·q_i − r_i)/M_i + γ·exp(−θ·o_i)] / norm
    # ------------------------------------------------------------------
    def calculate_network_load(self, vi, vj,
                               alpha=0.3, beta=0.3, gamma=0.2, theta=0.05) -> float:
        d_q = len(vi.data_queue)
        h = 5.0  # تاریخچه میانگین (پیش‌فرض)
        q_i = np.random.uniform(1.0, 5.0)  # نرخ تولید داده
        r_i = np.random.uniform(0.0, 3.0)  # نرخ دریافت
        M_i = vi.max_queue_size
        o_i = len(vi.data_queue)

        # همسایگان هم در بار شبکه نقش دارند
        neighbor_density = min(len(vi.neighbors) / 15.0, 1.0)

        load = (d_q + alpha * h) / M_i
        load += (beta * q_i - r_i) / M_i
        load += gamma * np.exp(-theta * o_i)
        load += 0.2 * neighbor_density  # اضافه: چگالی همسایه

        return float(np.clip(load, 0.0, 1.0))

    # ------------------------------------------------------------------
    # فرمول (9): نرخ انتقال (Shannon)
    # R_ij = B · log2(1 + SNR)
    # ------------------------------------------------------------------
    def calculate_transmission_rate(self, vi, vj) -> float:
        d = vi.get_distance_to(vj)
        snr = self._snr(d)
        return float(self.B * np.log2(1.0 + snr))

    # ------------------------------------------------------------------
    # فرمول (12): نرخ خطای بیت (BPSK)
    # Pe_ij = 0.5 · erfc(√SNR)
    # ------------------------------------------------------------------
    def calculate_error_rate(self, vi, vj) -> float:
        d = vi.get_distance_to(vj)
        snr = self._snr(d)
        Pe = 0.5 * erfc(np.sqrt(snr))
        return float(np.clip(Pe, 1e-10, 1.0))

    # ------------------------------------------------------------------
    # تأخیر سرتاسری یک هاپ
    # delay = T_tx + T_prop + T_proc
    # ------------------------------------------------------------------
    def calculate_delay(self, vi, vj) -> float:
        R = self.calculate_transmission_rate(vi, vj)
        d = vi.get_distance_to(vj)
        tx_delay = (self.pkt_size * 8) / max(R, 1.0)
        prop_delay = d / self.c
        proc_delay = 0.001  # 1 ms ثابت
        return tx_delay + prop_delay + proc_delay

    # ------------------------------------------------------------------
    # بازگشت بردار نرمال‌شده ۴ معیار  [P, L, R_norm, Pe]
    # ------------------------------------------------------------------
    def get_all_metrics(self, vi, vj) -> np.ndarray:
        P = self.calculate_interruption_probability(vi, vj)
        L = self.calculate_network_load(vi, vj)
        R = self.calculate_transmission_rate(vi, vj)
        Pe = self.calculate_error_rate(vi, vj)
        R_max = self.B * np.log2(1.0 + 1e8)
        R_norm = float(np.clip(R / R_max, 0.0, 1.0))
        lqs = compute_lqs(P, L, R_norm, Pe)
        return np.array([P, L, R_norm, Pe, lqs], dtype=np.float32)
