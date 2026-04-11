# ============================================
# metrics.py - محاسبه معیارهای شبکه
# ============================================

import numpy as np
from scipy.special import erfc
from config import Config


class NetworkMetrics:
    """کلاس محاسبه معیارهای شبکه مطابق با فرمول‌های مقاله"""

    @staticmethod
    def calculate_transmission_rate(vehicle_i, vehicle_j):
        """
        محاسبه نرخ انتقال داده - فرمول (9) مقاله
        R'_ij(t) = B * log2(1 + (P_i * G_i * G_j * λ²) / ((4π * d_ij(t))² * N_0 * L))
        """
        d_ij = vehicle_i.get_distance_to(vehicle_j)
        if d_ij < 1:  # جلوگیری از تقسیم بر صفر
            d_ij = 1

        # محاسبه تلفات مسیر
        path_loss = NetworkMetrics.calculate_path_loss(d_ij)

        # SNR
        numerator = (Config.TRANSMIT_POWER * Config.ANTENNA_GAIN *
                     Config.ANTENNA_GAIN * Config.WAVELENGTH ** 2)
        denominator = ((4 * np.pi * d_ij) ** 2 * Config.NOISE_POWER_DENSITY * path_loss)

        snr = numerator / denominator

        # نرخ انتقال با فرمول شانون
        rate = Config.CHANNEL_BANDWIDTH * np.log2(1 + snr)

        return rate

    @staticmethod
    def calculate_path_loss(distance, epsilon=1.0):
        """
        محاسبه تلفات مسیر - فرمول (10) مقاله
        L(f, d_ij(t), ε) = L_free + L_multi + L_obs + L_other
        """
        c = 3e8  # سرعت نور
        f = c / Config.WAVELENGTH

        # تلفات فضای آزاد - فرمول (11)
        L_free = ((4 * np.pi * distance * f) / c) ** 2

        # تلفات چندمسیری (تصادفی)
        L_multi = np.random.uniform(1, 3) * epsilon

        # تلفات انسداد
        L_obs = np.random.uniform(1, 2) * epsilon

        # سایر تلفات
        L_other = np.random.uniform(1, 1.5) * epsilon

        return L_free * L_multi * L_obs * L_other

    @staticmethod
    def calculate_error_rate(vehicle_i, vehicle_j):
        """
        محاسبه نرخ خطای انتقال - فرمول (12) مقاله
        Pe'_ij(t) = 0.5 * erfc(sqrt(SNR))
        """
        d_ij = vehicle_i.get_distance_to(vehicle_j)
        if d_ij < 1:
            d_ij = 1

        path_loss = NetworkMetrics.calculate_path_loss(d_ij)

        numerator = (Config.TRANSMIT_POWER * Config.ANTENNA_GAIN *
                     Config.ANTENNA_GAIN * Config.WAVELENGTH ** 2)
        denominator = ((4 * np.pi * d_ij) ** 2 * Config.NOISE_POWER_DENSITY * path_loss)

        snr = numerator / denominator

        # نرخ خطا با تابع erfc
        error_rate = 0.5 * erfc(np.sqrt(snr))

        return min(error_rate, 1.0)

    @staticmethod
    def calculate_interruption_probability(vehicle_i, vehicle_j, T=1.0, epsilon=1.0):
        """
        محاسبه احتمال قطع ارتباط - فرمول (7) مقاله
        P_ij = 1 - exp(-∫λ(v_ij, d_ij(t), ε)dt)
        """
        v_ij = vehicle_i.get_relative_velocity(vehicle_j)
        d_ij = vehicle_i.get_distance_to(vehicle_j)

        # نرخ قطع لینک
        lambda_rate = (v_ij / Config.COMMUNICATION_RADIUS) * (d_ij / Config.COMMUNICATION_RADIUS)
        lambda_rate *= epsilon

        # انتگرال‌گیری ساده
        integral = lambda_rate * T

        P_ij = 1 - np.exp(-integral)

        return min(P_ij, 1.0)

    @staticmethod
    def calculate_network_load(vehicle_i, vehicle_j, neighbors, alpha=0.3, beta=0.3, gamma=0.2, theta=0.2):
        """
        محاسبه بار شبکه گره - فرمول (8) مقاله
        L_ij = Σ(d_ij + α*h_ij) + (β*q_i - r_i)/M_i + γ*exp(-θ*o_i)
        """
        # مقدار داده برای ارسال
        d_ij = len(vehicle_i.data_queue)

        # میانگین تاریخی
        h_ij = 5  # مقدار پیش‌فرض

        # نرخ تولید داده
        q_i = np.random.uniform(1, 5)

        # نرخ دریافت داده
        r_i = np.random.uniform(0, 3)

        # ظرفیت کل ارتباطی
        M_i = vehicle_i.queue_capacity

        # طول صف فعلی
        o_i = len(vehicle_i.data_queue)

        # محاسبه بار
        load = (d_ij + alpha * h_ij)
        load += (beta * q_i - r_i) / M_i
        load += gamma * np.exp(-theta * o_i)

        # نرمال‌سازی
        load = load / 100.0

        return min(max(load, 0), 1)