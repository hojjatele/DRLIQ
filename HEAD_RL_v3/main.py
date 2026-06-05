"""
main.py — HEAD-RL : خط لوله‌ی کامل آزمایش‌ها و تولید نمودارهای پایان‌نامه
=========================================================================
این اسکریپت به‌ترتیب انجام می‌دهد:
  1. آموزش الگوریتم پیشنهادی HEAD-RL  و ثبت منحنی‌های همگرایی
  2. آموزش الگوریتم پایه DRLIQ برای مقایسه‌ی همگرایی
  3. ارزیابیِ عادلانه‌ی همه‌ی الگوریتم‌ها روی سناریوهای یکسان (seed ثابت)
  4. آزمایش مقیاس‌پذیری بر حسب تعداد خودرو
  5. مطالعه‌ی Ablation (سهم هر مؤلفه‌ی نوآورانه)
  6. تولید ۱۰+ نمودار حرفه‌ای در پوشه‌ی figures/

اجرا:
    python main.py            # اجرای کامل
    python main.py --quick    # اجرای سریع برای تست
"""
import os, sys, json, time, warnings
import numpy as np
warnings.filterwarnings('ignore')

from config import (TRAINING_CONFIG, SCALABILITY_CONFIG, ABLATION_PROFILES,
                    DRL_CONFIG, ALGO_NAME)
from train import train_agent
from vanet_env import VANETEnvironment
from dqn_agent import DQNAgent
from baselines import (evaluate_policy, gpsr_policy, greedy_qos_policy,
                       random_policy, make_rl_policy, aodv_policy, DSRPolicy)
import plots

QUICK = '--quick' in sys.argv
NV_MAIN   = 80
EP_MAIN   = 1000 if QUICK else 5000
EP_ABL    = 600  if QUICK else 1800
EP_SCALE  = 600  if QUICK else 1500
N_EVAL    = 120  if QUICK else 350
SEED_EVAL = 90_000
RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def banner(t):
    print("\n" + "=" * 66 + f"\n  {t}\n" + "=" * 66)


def capture_route(env, policy_fn, seed, agent=None):
    """یک سناریو را اجرا و دنباله‌ی موقعیت‌های مسیر را ثبت می‌کند."""
    eps_bak = None
    if agent is not None:
        eps_bak = agent.epsilon; agent.epsilon = 0.0
    state = env.reset(seed=seed)
    route = [tuple(env.current_node.position)]
    done = False
    while not done and len(env.current_neighbors) > 0:
        a = policy_fn(env, state)
        prev = env.current_node
        state, _, done, info = env.step(a)
        if env.current_node is not prev:
            route.append(tuple(env.current_node.position))
    if agent is not None:
        agent.epsilon = eps_bak
    return route, info.get('success', False)


def topology_snapshot(env_h, agent_h, seed=90_000):
    """نمودار توپولوژی + مسیر HEAD-RL و GPSR روی یک سناریوی یکسان."""
    from baselines import make_rl_policy, gpsr_policy
    route_h, _ = capture_route(env_h, make_rl_policy(agent_h), seed, agent_h)
    route_g, _ = capture_route(env_h, gpsr_policy, seed)
    env_h.reset(seed=seed)
    positions = [tuple(v.position) for v in env_h.vehicles]
    edges = []
    for v in env_h.vehicles:
        for u in v.neighbors:
            if u.id > v.id:
                edges.append((tuple(v.position), tuple(u.position)))
    plots.plot_topology(positions, edges,
                        tuple(env_h.source.position), tuple(env_h.destination.position),
                        route_h=route_h, route_g=route_g)


def main():
    t0 = time.time()
    np.random.seed(2024)
    import torch
    torch.manual_seed(2024)   # تکرارپذیریِ مقداردهیِ اولیه‌ی شبکه‌ی Q

    # ── ۱) آموزش HEAD-RL ─────────────────────────────────────────────
    banner(f"1) Training proposed algorithm: {ALGO_NAME}  (nv={NV_MAIN}, ep={EP_MAIN})")
    agent_h, env_h, hist_h = train_agent('HEAD-RL', NV_MAIN, EP_MAIN, verbose=True,
                                         eval_every=200 if not QUICK else 100)
    os.makedirs('models', exist_ok=True)
    agent_h.save('models/headrl_main.pth')

    # ── ۲) آموزش DRLIQ (مقاله‌ی پایه) ───────────────────────────────
    banner(f"2) Training baseline: DRLIQ  (nv={NV_MAIN}, ep={EP_MAIN})")
    agent_d, env_d, hist_d = train_agent('DRLIQ', NV_MAIN, EP_MAIN, verbose=True,
                                         eval_every=200 if not QUICK else 100)

    # ── ۳) ارزیابیِ عادلانه روی سناریوهای یکسان ──────────────────────
    banner(f"3) Fair evaluation on {N_EVAL} identical scenarios")
    results = {}
    results['HEAD-RL']  = evaluate_policy(env_h, make_rl_policy(agent_h), N_EVAL, SEED_EVAL, agent_h)
    results['DRLIQ']    = evaluate_policy(env_d, make_rl_policy(agent_d), N_EVAL, SEED_EVAL, agent_d)
    results['GPSR']     = evaluate_policy(env_h, gpsr_policy,      N_EVAL, SEED_EVAL)
    results['AODV']     = evaluate_policy(env_h, aodv_policy,      N_EVAL, SEED_EVAL)
    results['DSR']      = evaluate_policy(env_h, DSRPolicy(),      N_EVAL, SEED_EVAL)
    results['GreedyQoS']= evaluate_policy(env_h, greedy_qos_policy,N_EVAL, SEED_EVAL)
    results['Random']   = evaluate_policy(env_h, random_policy,    N_EVAL, SEED_EVAL)

    print(f"\n{'Algorithm':11s} {'PDR':>7s} {'Delay':>9s} {'Hops':>6s} {'NRL':>6s} {'Thrpt':>7s} {'QoS':>6s}")
    print("-" * 60)
    for a, r in results.items():
        print(f"{a:11s} {r['pdr']*100:6.2f}% {r['delay']:7.2f}ms {r['hops']:6.2f} "
              f"{r['overhead']:6.2f} {r['throughput']:6.2f} {r['qos']:6.3f}")

    # ── ۴) مقیاس‌پذیری ───────────────────────────────────────────────
    banner("4) Scalability experiment")
    counts = SCALABILITY_CONFIG['vehicle_counts']
    sc = {a: {} for a in ['HEAD-RL', 'DRLIQ', 'GPSR', 'AODV', 'DSR']}
    for n in counts:
        print(f"  • {n} vehicles ...", flush=True)
        a_sc, e_sc, _ = train_agent('HEAD-RL', n, EP_SCALE, verbose=False,
                                     eval_every=EP_SCALE + 1)
        a_dq, e_dq, _ = train_agent('DRLIQ', n, EP_SCALE, verbose=False,
                                     eval_every=EP_SCALE + 1)
        sc['HEAD-RL'][n] = evaluate_policy(e_sc, make_rl_policy(a_sc), N_EVAL//2, SEED_EVAL, a_sc)
        sc['DRLIQ'][n]   = evaluate_policy(e_dq, make_rl_policy(a_dq), N_EVAL//2, SEED_EVAL, a_dq)
        sc['GPSR'][n]    = evaluate_policy(e_sc, gpsr_policy,  N_EVAL//2, SEED_EVAL)
        sc['AODV'][n]    = evaluate_policy(e_sc, aodv_policy,  N_EVAL//2, SEED_EVAL)
        sc['DSR'][n]     = evaluate_policy(e_sc, DSRPolicy(),  N_EVAL//2, SEED_EVAL)

    # ── ۵) Ablation ─────────────────────────────────────────────────
    banner("5) Ablation study")
    ab = {}
    for prof in ['HEAD-RL', '-Fuzzy', '-Cluster', '-Shaping', 'DRLIQ']:
        print(f"  • profile {prof} ...", flush=True)
        a_ab, e_ab, _ = train_agent(prof, NV_MAIN, EP_ABL, verbose=False,
                                     eval_every=EP_ABL + 1)
        ab[prof] = evaluate_policy(e_ab, make_rl_policy(a_ab), N_EVAL//2, SEED_EVAL, a_ab)

    # ── ۶) تولید نمودارها ────────────────────────────────────────────
    banner("6) Generating figures")
    plots.plot_training_curves(hist_h)
    plots.plot_convergence_compare(hist_h, hist_d)
    plots.plot_metric_bars(results)
    plots.plot_scalability(counts, sc)
    plots.plot_delay_cdf(results)
    plots.plot_boxplots(results)
    plots.plot_radar(results)
    plots.plot_ablation(ab)
    plots.plot_heatmap(counts, sc)
    plots.plot_improvement(results)
    topology_snapshot(env_h, agent_h)

    # ── ذخیره‌ی خلاصه‌ی عددی ─────────────────────────────────────────
    summary = {a: {k: float(v) for k, v in r.items()
                   if k in ('pdr', 'delay', 'hops', 'overhead', 'throughput', 'qos')}
               for a, r in results.items()}
    with open(os.path.join(RESULTS_DIR, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    banner(f"DONE in {(time.time()-t0)/60:.1f} min — figures in figures/  summary in results/summary.json")


if __name__ == '__main__':
    main()
