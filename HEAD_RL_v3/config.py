"""
config.py — HEAD-RL (نسخه‌ی بازطراحی‌شده برای پایان‌نامه)
=========================================================
بازطراحی کامل نسبت به نسخه‌ی قبلی برای رفع دو مشکل ریشه‌ای:

  (۱) Reward Hacking:
      پاداش میان‌مسیریِ انباشتی حذف و با «پاداش شکل‌دهیِ مبتنی بر پتانسیل»
      (Potential-Based Reward Shaping) جایگزین شد که اثبات‌شده مسیر-ناوردا
      است و عامل را به مسیرهای کوتاه و قابل‌اعتماد سوق می‌دهد.

  (۲) کالیبراسیون معیارها:
      مدل نرخ خطا (Pe) و نرخ انتقال (R) به‌صورت فیزیکی درست بازنویسی شد تا
      «کیفیت لینک» واقعاً به فاصله/SNR وابسته باشد و QoS سیگنال معنادار بدهد.

ساختار feature-toggle برای مطالعه‌ی Ablation اضافه شد تا بتوان سهم هر مؤلفه را
به‌صورت کمی نشان داد.
"""
import numpy as np

ALGO_NAME = "HEAD-RL"

# =============================================================================
# محیط شبیه‌سازی
# =============================================================================
SIMULATION_AREA = {
    'width':  1500,   # متر
    'height': 1500,   # متر
}

VEHICLE_CONFIG = {
    'num_vehicles':         80,    # چگالی واقع‌گرایانه‌ی شهری (گزینه‌های رله‌ی متنوع)
    'min_speed':             5,    # m/s
    'max_speed':            20,    # m/s
    'communication_radius': 300,   # متر
}

# توپولوژی: 'clustered' = خوشه‌ای/حفره‌دار (واقع‌گرایانه، نمایش ضعف void در GPSR)
#            'grid'      = شبکه‌ای یکنواخت
TOPOLOGY = {
    'mode':       'clustered',
    'num_clusters': 6,
    'spread':     130.0,   # پراکندگیِ خودروها حول مرکز خوشه (متر)
}

# پارامترهای ارتباطی (استاندارد DSRC در 5.9 GHz)
COMM_CONFIG = {
    'bandwidth':        10e6,    # 10 MHz
    'transmit_power':    0.5,    # W
    'antenna_gain_tx':   2.0,
    'antenna_gain_rx':   2.0,
    'frequency':         5.9e9,  # 5.9 GHz
    'noise_power':       1e-10,  # W
    'speed_of_light':    3e8,
    'packet_size':       1024,   # bytes
}
COMM_CONFIG['wavelength'] = COMM_CONFIG['speed_of_light'] / COMM_CONFIG['frequency']

# فاصله‌ی مرجع برای نرمال‌سازیِ نرخ انتقال (نزدیک‌ترین لینک با کیفیت)
COMM_CONFIG['ref_distance'] = 40.0   # متر

# =============================================================================
# پارامترهای DRL
# state per-neighbor = [P, L, R_norm, Pe, LQS, dist_progress]  → 6 بُعد
# =============================================================================
DRL_CONFIG = {
    'state_dim':      6,
    'max_neighbors':  15,
    'hidden_layers':  [256, 256, 128],
    'learning_rate':  5e-4,
    'gamma':          0.90,
    'gamma_min':      0.88,
    'gamma_max':      0.94,
    'updates_per_step': 2,
    'epsilon_start':  1.0,
    'epsilon_end':    0.02,
    'epsilon_decay':  0.9970,    # exponential decay
    'batch_size':     128,
    'memory_size':    100000,
    'tau':            0.01,      # soft update
    'target_update_freq': 2,
    'warmup_steps':   1000,      # قبل از این تعداد گام، فقط تجربه جمع می‌شود
    'double_dqn':     True,
}
DRL_CONFIG['observation_dim'] = DRL_CONFIG['max_neighbors'] * DRL_CONFIG['state_dim']

# =============================================================================
# اهداف QoS (برای گزارش)
# =============================================================================
QOS_TARGETS = {
    'P_target':  0.1,
    'L_target':  0.3,
    'R_target':  5e6,
    'Pe_target': 0.01,
}

# =============================================================================
# پارامترهای آموزش
# =============================================================================
TRAINING_CONFIG = {
    'num_episodes':          2500,
    'max_steps_per_episode':  25,
    'eval_episodes':         300,   # تعداد سناریوهای ثابتِ ارزیابیِ عادلانه
    'print_every':           100,
    'eval_seed_base':        10_000,  # سناریوهای ارزیابی روی seed ثابت
}

# =============================================================================
# آزمایش مقیاس‌پذیری
# =============================================================================
SCALABILITY_CONFIG = {
    'vehicle_counts':      [20, 40, 60, 80, 100],
    'episodes_per_count':  1200,
    'eval_runs':           200,
}

# =============================================================================
# یادگیری انطباقی (Adaptive γ / lr بر اساس واریانس پاداش)
# =============================================================================
ADAPTIVE_CONFIG = {
    'enabled':         True,
    'window':          30,
    'var_high_thresh': 25.0,
    'var_low_thresh':  5.0,
    'gamma_step':      0.002,
    'lr_step':         2e-5,
    'lr_min':          1e-5,
    'lr_max':          1e-3,
}

# =============================================================================
# منطق فازی (Link Quality Score)
# =============================================================================
FUZZY_CONFIG = {
    'enabled':    True,
    'lqs_weight': 0.40,   # وزن LQS فازی در ترکیب کیفیت لینک
}

# =============================================================================
# خوشه‌بندی پویا
# =============================================================================
CLUSTER_CONFIG = {
    'enabled':           True,
    'cluster_radius':    350.0,
    'delivery_ch_bonus': 1.0,   # پاداش کوچک برای استفاده از CH در تحویل موفق
}

# =============================================================================
# EMA Smoothing معیارها (کاهش نویز اندازه‌گیری)
# =============================================================================
NOISE_CONFIG = {
    'enabled': True,
    'alpha':   0.4,
}

# =============================================================================
# تابع پاداش — پاداش شکل‌دهیِ مبتنی بر پتانسیل (Potential-Based Shaping)
# =============================================================================
REWARD_CONFIG = {
    'goal_reward':     10.0,   # پاداش پایه‌ی تحویل موفق
    'fail_penalty':    -6.0,   # جریمه‌ی شکست (کمتر تا عامل بیش‌ازحد محافظه‌کار نشود)
    'step_cost':        0.40,  # هزینه‌ی هر هاپ (تشویق مسیر کوتاه)
    'shaping_scale':   16.0,   # ضریب پاداش پتانسیلِ پیشرفت (تلسکوپی)
    'drop_penalty':     6.5,   # جریمه‌ی فوریِ ریسکِ افت لینک (آگاهیِ قابلیت‌اطمینان)
    'lqs_bonus':        0.60,  # پاداش کیفیت لینک در هر هاپ (حول 0.5 متمرکز)
    'hop_efficiency':   0.15,  # پاداش تحویل با هاپ کم
    'qos_delivery':     1.5,   # پاداش QoS میانگین مسیر هنگام تحویل
}

# =============================================================================
# مدل قابلیت اطمینان لینک (Packet Drop)
#   احتمال افت بسته در هر هاپ بر اساس Pe و احتمال قطع P
# =============================================================================
LINK_CONFIG = {
    'drop_from_pe':   0.45,   # سهم نرخ خطا در افت بسته
    'drop_from_intr': 0.06,   # سهم احتمال قطع لینک در افت بسته
    'drop_clip':      0.22,   # سقف احتمال افت در هر هاپ
}

# =============================================================================
# پیکربندیِ Ablation — برای نمایش سهم هر مؤلفه‌ی نوآورانه
#   هر کلید مجموعه‌ای از مؤلفه‌های فعال را تعریف می‌کند.
# =============================================================================
FEATURE_FLAGS = {
    'fuzzy':       True,   # LQS فازی
    'cluster':     True,   # خوشه‌بندی پویا
    'dist_dim':    True,   # بُعد ششم (dist_to_dst)
    'adaptive':    True,   # یادگیری انطباقی
    'smoothing':   True,   # EMA smoothing
    'shaping':     True,   # پاداش مبتنی بر پتانسیل
}

# پروفایل‌های مقایسه‌ای: HEAD-RL کامل در برابر DRLIQ پایه و حالت‌های Ablation
ABLATION_PROFILES = {
    'HEAD-RL': dict(fuzzy=True,  cluster=True,  dist_dim=True,
                    adaptive=True, smoothing=True, shaping=True),
    # DRLIQ پایه: مسیریابِ RL با آگاهیِ جغرافیایی و QoS، اما فاقد نوآوری‌های
    # HEAD-RL (منطق فازی، پاداشِ آگاه از قابلیت‌اطمینان، خوشه‌بندی، یادگیری انطباقی)
    'DRLIQ':   dict(fuzzy=False, cluster=False, dist_dim=True,
                    adaptive=False, smoothing=True, shaping=False),
    '-Fuzzy':  dict(fuzzy=False, cluster=True,  dist_dim=True,
                    adaptive=True, smoothing=True, shaping=True),
    '-Cluster':dict(fuzzy=True,  cluster=False, dist_dim=True,
                    adaptive=True, smoothing=True, shaping=True),
    '-Shaping':dict(fuzzy=True,  cluster=True,  dist_dim=True,
                    adaptive=True, smoothing=True, shaping=False),
    # ── حالت‌های تکمیلیِ Ablation (اصلاحات داوری) ─────────────────────
    '-Adaptive':dict(fuzzy=True, cluster=True,  dist_dim=True,
                    adaptive=False, smoothing=True, shaping=True),
    '-EMA':    dict(fuzzy=True,  cluster=True,  dist_dim=True,
                    adaptive=True, smoothing=False, shaping=True),
    '-Risk':   dict(fuzzy=True,  cluster=True,  dist_dim=True,
                    adaptive=True, smoothing=True, shaping=True, risk=False),
    '-LQSReward':dict(fuzzy=True, cluster=True, dist_dim=True,
                    adaptive=True, smoothing=True, shaping=True, lqs_reward=False),
    '-DistDim':dict(fuzzy=True,  cluster=True,  dist_dim=False,
                    adaptive=True, smoothing=True, shaping=True),
    '-Fuzzy-Cluster':dict(fuzzy=False, cluster=False, dist_dim=True,
                    adaptive=True, smoothing=True, shaping=True),
    '-Fuzzy-Cluster-Adaptive':dict(fuzzy=False, cluster=False, dist_dim=True,
                    adaptive=False, smoothing=True, shaping=True),
}
