"""
fuzzy_module.py — HEAD-RL v2/v3
محاسبه Link Quality Score (LQS) با منطق فازی ساده
ورودی: P, L, R_norm, Pe  همه در [0,1]
خروجی: LQS در [0,1]
"""
import numpy as np

def _trimf(x: float, a: float, b: float, c: float) -> float:
    """تابع عضویت مثلثی"""
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / max(b - a, 1e-9)
    return (c - x) / max(c - b, 1e-9)

def _trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """تابع عضویت ذوزنقه‌ای"""
    if x <= a or x >= d:
        return 0.0
    if x <= b:
        return (x - a) / max(b - a, 1e-9)
    if x <= c:
        return 1.0
    return (d - x) / max(d - c, 1e-9)

def compute_lqs(P: float, L: float, R_norm: float, Pe: float) -> float:
    """
    LQS فازی:
      - P  (interruption): کمتر بهتر
      - L  (load):         کمتر بهتر
      - R_norm (rate):     بیشتر بهتر
      - Pe (error):        کمتر بهتر
    """
    # ── فازی‌سازی ─────────────────────────────────────────────
    # کیفیت لینک بر اساس P
    p_good = _trapmf(P,  0.0, 0.0, 0.15, 0.35)
    p_med  = _trimf( P,  0.2, 0.4,  0.65)
    p_bad  = _trapmf(P,  0.5, 0.7,  1.0, 1.0)

    # کیفیت بار
    l_low  = _trapmf(L,  0.0, 0.0, 0.20, 0.40)
    l_mid  = _trimf( L,  0.3, 0.5,  0.70)
    l_high = _trapmf(L,  0.6, 0.8,  1.0, 1.0)

    # نرخ انتقال
    r_high = _trapmf(R_norm, 0.6, 0.8, 1.0, 1.0)
    r_mid  = _trimf( R_norm, 0.3, 0.55, 0.75)
    r_low  = _trapmf(R_norm, 0.0, 0.0, 0.25, 0.45)

    # نرخ خطا
    pe_low  = _trapmf(Pe, 0.0, 0.0, 0.02, 0.08)
    pe_med  = _trimf( Pe, 0.05, 0.15, 0.30)
    pe_high = _trapmf(Pe, 0.2, 0.4,  1.0, 1.0)

    # ── قوانین فازی ───────────────────────────────────────────
    # خروجی: excellent (0.9), good (0.7), medium (0.5), poor (0.3), bad (0.1)
    rules = [
        (min(p_good, l_low,  r_high, pe_low),  0.90),
        (min(p_good, l_low,  r_high, pe_med),  0.80),
        (min(p_good, l_mid,  r_high, pe_low),  0.75),
        (min(p_good, l_low,  r_mid,  pe_low),  0.70),
        (min(p_med,  l_low,  r_high, pe_low),  0.70),
        (min(p_med,  l_mid,  r_mid,  pe_med),  0.50),
        (min(p_med,  l_high, r_mid,  pe_med),  0.40),
        (min(p_bad,  l_mid,  r_mid,  pe_med),  0.35),
        (min(p_bad,  l_high, r_low,  pe_high), 0.10),
        (min(p_bad,  l_high, r_low,  pe_med),  0.20),
        (min(p_med,  l_high, r_low,  pe_high), 0.25),
    ]

    # defuzzification — weighted average
    num = sum(strength * output for strength, output in rules)
    den = sum(strength for strength, _ in rules)
    if den < 1e-9:
        # fallback: میانگین ساده
        lqs = 0.30*(1-P) + 0.30*(1-L) + 0.25*R_norm + 0.15*(1-Pe)
        return float(np.clip(lqs, 0.0, 1.0))

    return float(np.clip(num / den, 0.0, 1.0))
