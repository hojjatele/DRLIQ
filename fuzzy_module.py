"""
fuzzy_module.py  — ماژول منطق فازی برای محاسبه Link Quality Score (LQS)
بر اساس ایده HEAD-RL در پروپوزال:
  ورودی : P_interrupt, L_load, R_norm, Pe  (هر کدام ∈ [0,1])
  خروجی : LQS ∈ [0,1]  — 1 = بهترین کیفیت لینک
پیاده‌سازی سبک (بدون نیاز به scikit-fuzzy):
  - توابع عضویت ذوزنقه‌ای و مثلثی
  - استنتاج Mamdani ساده‌شده
  - defuzzification وزن‌دار (centroid approximation)
"""
import numpy as np


class FuzzyLinkQuality:
    """ارزیاب کیفیت لینک با منطق فازی"""

    # ─── توابع عضویت پایه ──────────────────────────────────────────
    @staticmethod
    def _trap(x: float, a: float, b: float, c: float, d: float) -> float:
        """تابع عضویت ذوزنقه‌ای"""
        if x <= a or x >= d:
            return 0.0
        if x < b:
            return (x - a) / (b - a + 1e-9)
        if x <= c:
            return 1.0
        return (d - x) / (d - c + 1e-9)

    @staticmethod
    def _tri(x: float, a: float, b: float, c: float) -> float:
        """تابع عضویت مثلثی"""
        if x <= a or x >= c:
            return 0.0
        if x <= b:
            return (x - a) / (b - a + 1e-9)
        return (c - x) / (c - b + 1e-9)

    # ─── فازی‌سازی هر متریک ────────────────────────────────────────
    def _fuzz_p(self, P):
        """P_interrupt: کمتر = بهتر"""
        good   = self._trap(P, 0.0, 0.0, 0.10, 0.25)
        medium = self._tri (P, 0.10, 0.30, 0.55)
        bad    = self._trap(P, 0.40, 0.55, 1.0,  1.0)
        return good, medium, bad

    def _fuzz_l(self, L):
        """L_load: کمتر = بهتر"""
        good   = self._trap(L, 0.0, 0.0, 0.20, 0.40)
        medium = self._tri (L, 0.20, 0.40, 0.65)
        bad    = self._trap(L, 0.50, 0.65, 1.0,  1.0)
        return good, medium, bad

    def _fuzz_r(self, R):
        """R_norm: بیشتر = بهتر  (معکوس دو مورد قبل)"""
        bad    = self._trap(R, 0.0, 0.0, 0.20, 0.40)
        medium = self._tri (R, 0.25, 0.50, 0.72)
        good   = self._trap(R, 0.55, 0.72, 1.0,  1.0)
        return good, medium, bad

    def _fuzz_pe(self, Pe):
        """Pe (BER): کمتر = بهتر"""
        good   = self._trap(Pe, 0.0,  0.0,  0.01, 0.05)
        medium = self._tri (Pe, 0.01, 0.05, 0.12)
        bad    = self._trap(Pe, 0.08, 0.15, 1.0,  1.0)
        return good, medium, bad

    # ─── استنتاج و defuzzification ─────────────────────────────────
    def compute_lqs(self, P: float, L: float, R_norm: float, Pe: float) -> float:
        """
        محاسبه Link Quality Score
        Returns: LQS ∈ [0,1]  — مقدار بالاتر یعنی لینک بهتر
        """
        pg, pm, pb = self._fuzz_p(P)
        lg, lm, lb = self._fuzz_l(L)
        rg, rm, rb = self._fuzz_r(R_norm)
        eg, em, eb = self._fuzz_pe(Pe)

        # قوانین فازی (Mamdani - حداقل هر شرط)
        # ─ کیفیت بالا ─
        q_high  = min(pg, lg, rg, eg)               # همه خوب
        q_high  = max(q_high, min(pg, rg))           # P و R خوب
        q_high  = max(q_high, min(lg, eg))           # L و Pe خوب

        # ─ کیفیت متوسط ─
        q_med   = min(pm, rm)
        q_med   = max(q_med, min(pg, rm))
        q_med   = max(q_med, min(pm, rg))
        q_med   = max(q_med, min(lm, em))

        # ─ کیفیت پایین ─
        q_low   = max(pb, lb, rb, eb)               # هر کدام بد → کل بد
        q_low   = min(q_low, 1.0)

        # Defuzzification: centroid ساده‌شده
        # مراکز: high=0.85, med=0.50, low=0.15
        num = q_high * 0.85 + q_med * 0.50 + q_low * 0.15
        den = q_high + q_med + q_low + 1e-9
        return float(np.clip(num / den, 0.0, 1.0))


# Singleton برای استفاده مستقیم
_fuzzy_evaluator = FuzzyLinkQuality()


def compute_lqs(P: float, L: float, R_norm: float, Pe: float) -> float:
    """واسط سطح بالا — مستقیم قابل import"""
    return _fuzzy_evaluator.compute_lqs(P, L, R_norm, Pe)
