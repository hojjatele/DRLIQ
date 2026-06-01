"""
config.py — HEAD-RL v3
اصلاحات نسبت به v2:
  - CLUSTER_CONFIG: cluster bonus فقط در تحویل موفق + hop_penalty جدید
  - epsilon_decay: 0.9990 → 0.9975  (سریع‌تر برای همگرایی بهتر)
  - max_steps_per_episode: 30 → 20  (← کاهش برای جلوگیری از مسیرهای طولانی)
"""
import numpy as np

SIMULATION_AREA = {
    'width':  1500,
    'height': 1500,
}

VEHICLE_CONFIG = {
    'num_vehicles':         30,
    'min_speed':             5,
    'max_speed':            20,
    'communication_radius': 300,
}

COMM_CONFIG = {
    'bandwidth':        10e6,
    'transmit_power':    0.5,
    'antenna_gain_tx':   2.0,
    'antenna_gain_rx':   2.0,
    'frequency':         5.9e9,
    'noise_power':       1e-10,
    'speed_of_light':    3e8,
    'packet_size':       1024,
}
COMM_CONFIG['wavelength'] = COMM_CONFIG['speed_of_light'] / COMM_CONFIG['frequency']

# =============================================================================
DRL_CONFIG = {
    'state_dim':      6,
    'max_neighbors':  15,
    'hidden_layers':  [256, 256, 128],
    'learning_rate':  0.0003,
    'gamma':          0.99,
    'gamma_min':      0.90,
    'gamma_max':      0.995,
    'epsilon_start':  1.0,
    'epsilon_end':    0.08,
    'epsilon_decay':  0.9985,       # ← v3: سریع‌تر از v2 (0.9990)
    'batch_size':     64,
    'memory_size':    50000,
    'tau':            0.005,
    'target_update_freq': 5,
}
DRL_CONFIG['observation_dim'] = DRL_CONFIG['max_neighbors'] * DRL_CONFIG['state_dim']

# =============================================================================
QOS_TARGETS = {
    'P_target':  0.1,
    'L_target':  0.3,
    'R_target':  5e6,
    'Pe_target': 0.01,
}

# =============================================================================
TRAINING_CONFIG = {
    'num_episodes':          5000,
    'max_steps_per_episode': 20,    # ← v3: 30→20 تا مسیرهای کوتاه‌تر تشویق شوند
    'eval_episodes':         200,
    'print_every':           100,
}

# =============================================================================
SCALABILITY_CONFIG = {
    'vehicle_counts':      [10, 20, 30, 50, 80, 100],
    'episodes_per_count':  600,
    'eval_runs':           100,
}

# =============================================================================
ADAPTIVE_CONFIG = {
    'window':          20,
    'var_high_thresh': 150,
    'var_low_thresh':  40,
    'gamma_step':      0.001,
    'lr_step':         0.00002,
}

# =============================================================================
FUZZY_CONFIG = {
    'enabled':    True,
    'lqs_weight': 0.42,
}

# =============================================================================
# Cluster Config — v3: اصلاح reward hacking
# =============================================================================
CLUSTER_CONFIG = {
    'enabled':            True,
    # ← v3: این دو مقدار حذف شدند (در هاپ‌های میانی bonus نداریم)
    # 'ch_reward_bonus':  0.6   ← حذف
    # 'same_cluster_bonus': 0.3 ← حذف

    # پاداش CH فقط در هنگام تحویل موفق
    'delivery_ch_bonus':  2.5,  # ← v3: جدید — تحویل از طریق CH

    # جریمه هاپ اضافی برای جلوگیری از Reward Hacking
    'hop_penalty':       -0.15, # ← v3: جدید — در هر هاپ میانی
}

# =============================================================================
NOISE_CONFIG = {
    'enabled': True,
    'alpha':   0.35,
}
