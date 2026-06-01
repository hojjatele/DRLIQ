"""
config.py — HEAD-RL
تغییرات نسبت به DRLIQ اصلی:
  - state_dim: 4 → 5  (اضافه شدن LQS فازی)
  - اضافه شدن gamma_min و gamma_max به DRL_CONFIG
  - اضافه شدن observation_dim محاسبه‌شده
  - اضافه شدن ADAPTIVE_CONFIG
  - اضافه شدن FUZZY_CONFIG
"""
import numpy as np

# =============================================================================
# Simulation Parameters
# =============================================================================
SIMULATION_AREA = {
    'width':  1500,   # متر
    'height': 1500,   # متر
}

# Vehicle Parameters
VEHICLE_CONFIG = {
    'num_vehicles':         30,
    'min_speed':             5,   # m/s (~18 km/h)
    'max_speed':            20,   # m/s (~72 km/h)
    'communication_radius': 300,  # متر
}

# پارامترهای ارتباطی (5.9 GHz DSRC استاندارد)
COMM_CONFIG = {
    'bandwidth':        10e6,   # 10 MHz
    'transmit_power':    0.5,   # Watt
    'antenna_gain_tx':   2.0,
    'antenna_gain_rx':   2.0,
    'frequency':         5.9e9, # 5.9 GHz
    'noise_power':       1e-10, # Watt
    'speed_of_light':    3e8,
    'packet_size':       1024,  # bytes
}
COMM_CONFIG['wavelength'] = COMM_CONFIG['speed_of_light'] / COMM_CONFIG['frequency']

# =============================================================================
# DRL Parameters
# =============================================================================
DRL_CONFIG = {
    'state_dim':      5,            # ← تغییر: P, L, R_norm, Pe, LQS
    'max_neighbors':  15,
    'hidden_layers':  [256, 256, 128],
    'learning_rate':  0.0003,
    'gamma':          0.99,
    'gamma_min':      0.90,         # ← جدید: حداقل gamma انطباقی
    'gamma_max':      0.995,        # ← جدید: حداکثر gamma انطباقی
    'epsilon_start':  1.0,
    'epsilon_end':    0.05,
    'epsilon_decay':  0.9985,
    'batch_size':     64,
    'memory_size':    50000,
    'tau':            0.005,        # soft update
    'target_update_freq': 5,
}
# observation_dim به‌صورت خودکار محاسبه می‌شود: 15 × 5 = 75
DRL_CONFIG['observation_dim'] = DRL_CONFIG['max_neighbors'] * DRL_CONFIG['state_dim']

# =============================================================================
# اهداف QoS
# =============================================================================
QOS_TARGETS = {
    'P_target':  0.1,
    'L_target':  0.3,
    'R_target':  5e6,   # bps
    'Pe_target': 0.01,
}

# =============================================================================
# پارامترهای آموزش
# =============================================================================
TRAINING_CONFIG = {
    'num_episodes':          3000,
    'max_steps_per_episode':   30,
    'eval_episodes':          200,
    'print_every':            100,
}

# =============================================================================
# آزمایش مقیاس‌پذیری
# =============================================================================
SCALABILITY_CONFIG = {
    'vehicle_counts':      [10, 20, 30, 50, 80, 100],
    'episodes_per_count':  500,
    'eval_runs':           100,
}

# =============================================================================
# پارامترهای یادگیری انطباقی — ایده HEAD-RL  ← بلاک جدید
# =============================================================================
ADAPTIVE_CONFIG = {
    'window':          20,      # تعداد اپیزود برای محاسبه واریانس
    'var_high_thresh': 150,     # واریانس > این: محیط ناپایدار → gamma کاهش
    'var_low_thresh':  40,      # واریانس < این: محیط پایدار   → gamma افزایش
    'gamma_step':      0.001,   # گام تغییر gamma
    'lr_step':         0.00002, # گام تغییر learning rate
}

# =============================================================================
# پارامترهای فازی  ← بلاک جدید
# =============================================================================
FUZZY_CONFIG = {
    'enabled':    True,
    'lqs_weight': 0.35,   # وزن LQS در تابع پاداش
}
