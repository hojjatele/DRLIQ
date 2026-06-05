"""
baselines.py — الگوریتم‌های مقایسه و موتور ارزیابیِ عادلانه
============================================================
نکته‌ی کلیدی: همه‌ی الگوریتم‌ها روی «سناریوهای یکسان» (seed ثابت) ارزیابی
می‌شوند تا مقایسه منصفانه و آماری معتبر باشد.

  • GPSR        : نزدیک‌ترین همسایه به مقصد (مسیریابی جغرافیاییِ حریصانه)
  • GreedyQoS   : بهترین کیفیت لینک (LQS) بدون توجه به جغرافیا
  • Random      : انتخاب تصادفی
  • RL (HEAD-RL / DRLIQ): سیاست آموخته‌شده‌ی شبکه‌ی Q
"""
import numpy as np
from fuzzy_module import compute_lqs


def gpsr_policy(env, state):
    # همسایگان بر اساس فاصله تا مقصد مرتب‌اند → اندیس 0 نزدیک‌ترین است
    return 0


def random_policy(env, state):
    return int(np.random.randint(0, max(len(env.current_neighbors), 1)))


def greedy_qos_policy(env, state):
    best_a, best_q = 0, -1.0
    for a, nbr in enumerate(env.current_neighbors):
        P, L, Rn, Pe = env.link_metrics(nbr)
        q = compute_lqs(P, L, Rn, Pe)
        if q > best_q:
            best_q, best_a = q, a
    return best_a


def make_rl_policy(agent):
    def _policy(env, state):
        return agent.select_action(state, max(len(env.current_neighbors), 1))
    return _policy


def evaluate_policy(env, policy_fn, n_eval, seed_base, agent=None):
    """اجرای policy روی n_eval سناریوی ثابت و بازگرداندن معیارها + توزیع‌ها."""
    eps_bak = None
    if agent is not None:
        eps_bak = agent.epsilon
        agent.epsilon = 0.0

    PKT_BITS = 1024 * 8
    successes, delays, hops, qoss, txs, thr = [], [], [], [], [], []
    total_tx_all = 0.0   # کل ارسال‌ها در همه‌ی اپیزودها (موفق و ناموفق)
    for i in range(n_eval):
        state = env.reset(seed=seed_base + i)
        done, info = False, {}
        while not done:
            if len(env.current_neighbors) == 0:
                state, _, done, info = env.step(0)
                break
            a = policy_fn(env, state)
            state, _, done, info = env.step(a)
        total_tx_all += getattr(env, 'total_tx', info.get('hops', 0))
        ok = info.get('success', False)
        successes.append(1 if ok else 0)
        if ok:
            delays.append(info['delay'] * 1000.0)         # ms
            hops.append(info['hops'])                       # هاپ منطقی
            txs.append(info.get('tx', info['hops']))        # ارسال در مسیر موفق
            qoss.append(info.get('avg_qos', 0.0))
            thr.append(PKT_BITS / max(info['delay'], 1e-6) / 1e6)  # Mbps

    if agent is not None:
        agent.epsilon = eps_bak

    m = lambda x: float(np.mean(x)) if x else 0.0
    n_ok = sum(successes)
    # بار مسیریابی نرمال‌شده: کل ارسال‌ها ÷ بسته‌های تحویل‌شده
    nrl = (total_tx_all / n_ok) if n_ok > 0 else float('inf')
    return {
        'pdr':    float(np.mean(successes)) if successes else 0.0,
        'delay':  m(delays),
        'hops':   m(hops),
        'overhead': nrl,                     # Normalized Routing Load
        'tx_success': m(txs),                # ارسال در مسیرهای موفق
        'throughput': m(thr),                # Mbps
        'energy': nrl,                       # انرژی ∝ کل ارسال‌ها به‌ازای تحویل
        'qos':    m(qoss),
        'delays': delays,
        'hop_list': hops,
        'tx_list': txs,
        'successes': successes,
    }
