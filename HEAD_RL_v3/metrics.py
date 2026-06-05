"""
metrics.py — HEAD-RL (بازطراحی‌شده)
====================================
محاسبه‌ی معیارهای کیفیت لینک با کالیبراسیونِ فیزیکیِ درست.

اصلاح کلیدی نسبت به نسخه‌ی قبل:
  • نرخ خطا (Pe):  Pe = 0.5·exp(-SNR / SNR_SCALE)
      با SNR_SCALE کالیبره‌شده تا لینک‌های نزدیک کم‌خطا و لینک‌های لبه
      پرخطا شوند (در نسخه‌ی قبل به‌اشتباه برای همه‌ی لینک‌ها ≈0.5 بود).
  • نرخ انتقال (R_norm):  نسبت به نرخ مرجع در فاصله‌ی نزدیک نرمال می‌شود
      تا در بازه‌ی [0,1] گسترده شود (در نسخه‌ی قبل همیشه به ۱ اشباع می‌شد).

EMA smoothing برای کاهش نویزِ اندازه‌گیری حفظ شده است.
"""
import numpy as np
from config import COMM_CONFIG, NOISE_CONFIG, VEHICLE_CONFIG

# مقیاس SNR در مدل نرخ خطا — کالیبره‌شده تا:
#   لینک ~40m  → Pe ≈ 0.01    (قابل‌اعتماد)
#   لینک ~150m → Pe ≈ 0.04
#   لینک ~300m → Pe ≈ 0.22    (لبه‌ی برد، پرخطا)
_SNR_SCALE = 5.5

# انحراف معیار سایه‌افکنی لاگ-نرمال (dB) — مدل واقعیِ کانال بی‌سیم.
# دو همسایه با فاصله‌ی یکسان می‌توانند کیفیت لینک متفاوتی داشته باشند؛
# این تنوع همان چیزی است که مسیریابِ QoS-محور (HEAD-RL) از آن بهره می‌برد
# و GPSRِ صرفاً جغرافیایی آن را نادیده می‌گیرد.
_SHADOW_SIGMA_DB = 8.0


class MetricsCalculator:

    _R_max = COMM_CONFIG['bandwidth']

    def __init__(self):
        self._cache = {}
        self._shadow = {}   # سایه‌افکنیِ پایدار به‌ازای هر لینک در طول اپیزود
        self._alpha = NOISE_CONFIG['alpha']
        self._smoothing = NOISE_CONFIG['enabled']
        # نرخ مرجع برای نرمال‌سازی (در فاصله‌ی نزدیک)
        self._R_ref = self._shannon_rate(COMM_CONFIG['ref_distance'])

    def reset_cache(self):
        self._cache = {}
        self._shadow = {}

    def _shadow_factor(self, v1, v2) -> float:
        """ضریب خطیِ سایه‌افکنی (پایدار در طول اپیزود، متقارن)."""
        key = (min(v1.id, v2.id), max(v1.id, v2.id))
        if key not in self._shadow:
            self._shadow[key] = float(10 ** (np.random.normal(0, _SHADOW_SIGMA_DB) / 10))
        return self._shadow[key]

    # ── فیزیک لایه‌ی فیزیکی ────────────────────────────────────
    def _path_loss(self, dist: float) -> float:
        lam = COMM_CONFIG['wavelength']
        d   = max(dist, 1.0)
        return (lam / (4 * np.pi * d)) ** 2

    def _rx_power(self, dist: float) -> float:
        pl = self._path_loss(dist)
        return (COMM_CONFIG['transmit_power'] *
                COMM_CONFIG['antenna_gain_tx'] *
                COMM_CONFIG['antenna_gain_rx'] * pl)

    def _snr(self, dist: float) -> float:
        return self._rx_power(dist) / COMM_CONFIG['noise_power']

    def _shannon_rate(self, dist: float) -> float:
        return COMM_CONFIG['bandwidth'] * np.log2(1.0 + self._snr(dist))

    # ── معیارهای خام ──────────────────────────────────────────
    def _raw_interruption_probability(self, v1, v2) -> float:
        """احتمال قطع لینک بر اثر تحرک — به فاصله‌ی نسبی و سرعت نسبی وابسته است."""
        dist = v1.distance_to(v2)
        R    = VEHICLE_CONFIG['communication_radius']
        rel  = min(dist / R, 1.0)
        rv   = np.linalg.norm(np.array(v1.velocity) - np.array(v2.velocity))
        P    = 0.45 * rel + 0.25 * min(rv / 25.0, 1.0) + 0.05 * np.random.random()
        return float(np.clip(P, 0.0, 1.0))

    def _raw_network_load(self, v1, v2) -> float:
        """بار شبکه — به ازدحام همسایگی (تعداد همسایه‌ها) وابسته است."""
        n1 = max(len(v1.neighbors), 1)
        n2 = max(len(v2.neighbors), 1)
        L  = (n1 + n2) / 30.0 + 0.05 * np.random.random()
        return float(np.clip(L, 0.0, 1.0))

    def _snr_eff(self, v1, v2) -> float:
        """SNR مؤثر = SNR هندسی × سایه‌افکنی."""
        return self._snr(v1.distance_to(v2)) * self._shadow_factor(v1, v2)

    def _raw_rate_norm(self, v1, v2) -> float:
        """نرخ انتقال نرمال‌شده نسبت به نرخ مرجع — وابسته به SNR مؤثر."""
        snr  = self._snr_eff(v1, v2)
        rate = COMM_CONFIG['bandwidth'] * np.log2(1.0 + snr)
        rate += np.random.normal(0, 0.02 * self._R_ref)
        return float(np.clip(rate / self._R_ref, 0.0, 1.0))

    def _raw_error_rate(self, v1, v2) -> float:
        """نرخ خطای بیت — تابعی نزولی از SNR مؤثر (شامل سایه‌افکنی)."""
        snr = self._snr_eff(v1, v2)
        Pe  = 0.5 * np.exp(-snr / _SNR_SCALE) + 0.01 * np.random.random()
        return float(np.clip(Pe, 0.0, 1.0))

    # ── EMA smoothing و کش ────────────────────────────────────
    def get_metrics(self, v1, v2) -> np.ndarray:
        """آرایه‌ی [P, L, R_norm, Pe] با EMA smoothing."""
        key = (min(v1.id, v2.id), max(v1.id, v2.id))

        P  = self._raw_interruption_probability(v1, v2)
        L  = self._raw_network_load(v1, v2)
        Rn = self._raw_rate_norm(v1, v2)
        Pe = self._raw_error_rate(v1, v2)

        if not self._smoothing:
            return np.array([P, L, Rn, Pe], dtype=np.float32)

        if key not in self._cache:
            self._cache[key] = {'P': P, 'L': L, 'R': Rn, 'Pe': Pe}
        else:
            a = self._alpha
            c = self._cache[key]
            c['P']  = a * P  + (1 - a) * c['P']
            c['L']  = a * L  + (1 - a) * c['L']
            c['R']  = a * Rn + (1 - a) * c['R']
            c['Pe'] = a * Pe + (1 - a) * c['Pe']
        c = self._cache[key]
        return np.array([c['P'], c['L'], c['R'], c['Pe']], dtype=np.float32)

    # ── دسترسی منفرد (برای baseline‌ها) ───────────────────────
    def calculate_interruption_probability(self, v1, v2) -> float:
        return float(self.get_metrics(v1, v2)[0])

    def calculate_network_load(self, v1, v2) -> float:
        return float(self.get_metrics(v1, v2)[1])

    def calculate_transmission_rate(self, v1, v2) -> float:
        return float(self.get_metrics(v1, v2)[2]) * self._R_ref

    def calculate_error_rate(self, v1, v2) -> float:
        return float(self.get_metrics(v1, v2)[3])

    # ── تأخیر سرتاسری یک هاپ ──────────────────────────────────
    def calculate_delay(self, v1, v2) -> float:
        dist  = v1.distance_to(v2)
        rate  = max(COMM_CONFIG['bandwidth'] * np.log2(1.0 + self._snr_eff(v1, v2)), 1e3)
        prop  = dist / COMM_CONFIG['speed_of_light']
        trans = (COMM_CONFIG['packet_size'] * 8) / rate
        proc  = np.random.uniform(1e-4, 5e-4)
        # تأخیر صف‌بندی متناسب با بار شبکه
        queue = self._raw_network_load(v1, v2) * 1e-3
        return float(prop + trans + proc + queue)
