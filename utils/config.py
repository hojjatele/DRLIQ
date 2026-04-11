# ============================================
# config.py - تنظیمات پروژه
# ============================================

import numpy as np


class Config:
    # پارامترهای شبکه VANET
    SIMULATION_AREA = (2000, 2000)  # متر
    NUM_VEHICLES = 50
    VEHICLE_SPEED_RANGE = (10, 30)  # m/s
    COMMUNICATION_RADIUS = 300  # متر

    # پارامترهای فیزیکی
    CHANNEL_BANDWIDTH = 10e6  # 10 MHz
    TRANSMIT_POWER = 0.1  # وات
    ANTENNA_GAIN = 1.0
    WAVELENGTH = 0.05  # متر (برای فرکانس 6 GHz)
    NOISE_POWER_DENSITY = 1e-9

    # پارامترهای DRL
    STATE_DIM = 4  # P_ij, L_ij, R_ij, Pe_ij
    HIDDEN_DIM = 128
    LEARNING_RATE = 0.001
    GAMMA = 0.95  # ضریب تنزیل
    EPSILON_START = 1.0
    EPSILON_END = 0.01
    EPSILON_DECAY = 0.995
    BATCH_SIZE = 64
    BUFFER_SIZE = 10000
    TARGET_UPDATE_FREQ = 10

    # اهداف QoS
    P_TARGET = 0.1  # احتمال قطع هدف
    L_TARGET = 0.3  # بار شبکه هدف
    R_TARGET = 5e6  # نرخ انتقال هدف (bps)
    PE_TARGET = 0.01  # نرخ خطا هدف

    # پارامترهای شبیه‌سازی
    NUM_EPISODES = 500
    MAX_STEPS_PER_EPISODE = 200
    TIME_STEP = 0.1  # ثانیه


