"""
main.py - آموزش، ارزیابی، مقایسه الگوریتم‌ها و آزمایش مقیاس‌پذیری
اصلاحات:
  1. GPSR: نزدیک‌ترین همسایه به مقصد (جغرافیایی)
  2. Greedy: بهترین نرخ انتقال (QoS-based)
  3. اضافه‌شدن آزمایش مقیاس‌پذیری vs تعداد خودرو
"""
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from vanet_env import VANETEnvironment
from dqn_agent import DQNAgent
from config import TRAINING_CONFIG, DRL_CONFIG, SCALABILITY_CONFIG
from metrics import MetricsCalculator


# ══════════════════════════════════════════════════════════════════
def train_drliq(num_vehicles: int, num_episodes: int = None,
                verbose: bool = True) -> tuple:
    if num_episodes is None:
        num_episodes = TRAINING_CONFIG['num_episodes']

    env = VANETEnvironment(num_vehicles=num_vehicles)
    agent = DQNAgent(env.observation_dim, env.action_dim)

    ep_rewards, ep_successes, ep_delays, ep_hops, avg_rewards = [], [], [], [], []
    best_sr = 0.0

    for ep in tqdm(range(num_episodes), desc=f"Train ({num_vehicles} vehs)"):
        state = env.reset()
        total_r, done = 0.0, False
        info = {}

        while not done:
            va = list(range(len(env.current_neighbors)))
            action = agent.select_action(state, va) if va else 0
            next_s, reward, done, info = env.step(action)
            agent.memory.push(state, action, reward, next_s, done)
            agent.update()
            agent.soft_update()
            state = next_s
            total_r += reward

        agent.decay_epsilon()
        agent.update_adaptive_params(ep_rewards)
        ep_rewards.append(total_r)
        ep_successes.append(1 if info.get('success', False) else 0)
        if info.get('success', False):
            ep_delays.append(info['delay'])
            ep_hops.append(info['hops'])

        w = min(100, len(ep_rewards))
        avg = float(np.mean(ep_rewards[-w:]))
        avg_rewards.append(avg)

        if verbose and (ep + 1) % TRAINING_CONFIG['print_every'] == 0:
            sr = float(np.mean(ep_successes[-w:]))
            print(f"  Ep {ep + 1:4d}  AvgR={avg:.2f}  PDR={sr:.2%}"
                  f"  Delay={1000 * np.mean(ep_delays[-w:] or [0]):.1f}ms"
                  f"  Hops={np.mean(ep_hops[-w:] or [0]):.1f}"
                  f"  ε={agent.epsilon:.3f}  γ={agent.gamma:.4f}")
            if sr > best_sr:
                best_sr = sr
                os.makedirs('models', exist_ok=True)
                agent.save(f'models/best_{num_vehicles}v.pth')

    os.makedirs('models', exist_ok=True)
    agent.save(f'models/final_{num_vehicles}v.pth')
    return agent, env, {'rewards': ep_rewards, 'avg_rewards': avg_rewards,
                        'successes': ep_successes, 'delays': ep_delays,
                        'hops': ep_hops}


# ══════════════════════════════════════════════════════════════════
def _run_algorithm(env: VANETEnvironment, action_fn, n_ep: int = 200) -> dict:
    mc = MetricsCalculator()
    successes, delays, hops = [], [], []
    for _ in range(n_ep):
        state = env.reset()
        done = False
        info = {}
        while not done:
            va = list(range(len(env.current_neighbors)))
            if not va:
                break
            action = action_fn(state, va, env)
            state, _, done, info = env.step(action)
        successes.append(1 if info.get('success', False) else 0)
        if info.get('success', False):
            delays.append(info['delay'])
            hops.append(info['hops'])
    return {
        'pdr': float(np.mean(successes)),
        'avg_delay': float(np.mean(delays) if delays else 0.0),
        'avg_hops': float(np.mean(hops) if hops else 0.0),
    }


def compare_algorithms(agent: DQNAgent, env: VANETEnvironment,
                       n_ep: int = 200) -> dict:
    mc = MetricsCalculator()

    # ── DRLIQ ────────────────────────────────────────────
    def drliq_fn(s, va, e):
        agent.epsilon = 0.0  # بدون exploration در ارزیابی
        return agent.select_action(s, va)

    # ── Random ───────────────────────────────────────────
    def random_fn(s, va, e):
        return int(np.random.choice(va))

    # ── GPSR: نزدیک‌ترین همسایه به مقصد (جغرافیایی) ─────
    # همسایگان از قبل بر اساس فاصله به مقصد sort شده‌اند
    # → valid_actions[0] = نزدیک‌ترین به مقصد
    def gpsr_fn(s, va, e):
        return va[0]

    # ── Greedy QoS: بالاترین نرخ انتقال (R) ─────────────
    # کاملاً متفاوت از GPSR — بر اساس لینک نه جغرافیا
    def greedy_qos_fn(s, va, e):
        best_a, best_r = va[0], -1.0
        for a in va:
            if a < len(e.current_neighbors):
                nbr = e.current_neighbors[a]
                R = mc.calculate_transmission_rate(e.current_node, nbr)
                if R > best_r:
                    best_r, best_a = R, a
        return best_a

    results = {}
    for name, fn in [('DRLIQ', drliq_fn), ('GPSR', gpsr_fn),
                     ('GreedyQoS', greedy_qos_fn), ('Random', random_fn)]:
        print(f"  Evaluating {name}...")
        results[name] = _run_algorithm(env, fn, n_ep)

    print("\n{:<12} {:>7} {:>10} {:>7}".format("Algorithm", "PDR", "Delay(ms)", "Hops"))
    print("-" * 42)
    for name, r in results.items():
        print(f"{name:<12} {r['pdr']:>6.2%} {r['avg_delay'] * 1000:>9.2f}ms {r['avg_hops']:>6.1f}")
    return results


# ══════════════════════════════════════════════════════════════════
def scalability_experiment() -> dict:
    """
    آزمایش مقیاس‌پذیری: PDR، تأخیر و هاپ vs تعداد خودرو
    برای DRLIQ، GPSR، GreedyQoS، Random
    """
    counts = SCALABILITY_CONFIG['vehicle_counts']
    mc = MetricsCalculator()
    algos = ['DRLIQ', 'GPSR', 'GreedyQoS', 'Random']
    data = {a: {'pdr': [], 'delay': [], 'hops': []} for a in algos}

    for n in counts:
        print(f"\n=== Scalability: {n} vehicles ===")
        agent, env, _ = train_drliq(n,
                                    num_episodes=SCALABILITY_CONFIG['episodes_per_count'],
                                    verbose=False)
        agent.epsilon = 0.0
        res = compare_algorithms(agent, env,
                                 n_ep=SCALABILITY_CONFIG['eval_runs'])
        for a in algos:
            data[a]['pdr'].append(res[a]['pdr'] * 100)
            data[a]['delay'].append(res[a]['avg_delay'] * 1000)
            data[a]['hops'].append(res[a]['avg_hops'])

    _plot_scalability(counts, data, algos)
    return data


# ══════════════════════════════════════════════════════════════════
def _plot_training(metrics: dict, num_vehicles: int):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # پاداش آموزش
    axes[0, 0].plot(metrics['rewards'], alpha=0.25, color='steelblue', label='Episode')
    axes[0, 0].plot(metrics['avg_rewards'], color='red', lw=2, label='Avg-100')
    axes[0, 0].set(title='Training Rewards', xlabel='Episode', ylabel='Reward')
    axes[0, 0].legend();
    axes[0, 0].grid(alpha=0.3)

    # PDR
    w = 100
    sr = [np.mean(metrics['successes'][max(0, i - w):i + 1])
          for i in range(len(metrics['successes']))]
    axes[0, 1].plot(sr, color='green', lw=2)
    axes[0, 1].axhline(0.85, color='red', ls='--', label='Target 85%')
    axes[0, 1].set(title='Packet Delivery Ratio', xlabel='Episode', ylabel='PDR')
    axes[0, 1].set_ylim([0, 1.05]);
    axes[0, 1].legend();
    axes[0, 1].grid(alpha=0.3)

    # تأخیر
    if metrics['delays']:
        dm = [d * 1000 for d in metrics['delays']]
        axes[1, 0].plot(dm, alpha=0.4, color='orange')
        if len(dm) > 10:
            ma = np.convolve(dm, np.ones(10) / 10, mode='valid')
            axes[1, 0].plot(range(9, len(dm)), ma, color='red', lw=2, label='MA-10')
        axes[1, 0].set(title='End-to-End Delay', xlabel='Delivery #', ylabel='Delay (ms)')
        axes[1, 0].legend();
        axes[1, 0].grid(alpha=0.3)

    # هاپ
    if metrics['hops']:
        axes[1, 1].plot(metrics['hops'], alpha=0.4, color='purple')
        if len(metrics['hops']) > 10:
            ma = np.convolve(metrics['hops'], np.ones(10) / 10, mode='valid')
            axes[1, 1].plot(range(9, len(metrics['hops'])), ma, color='red', lw=2, label='MA-10')
        axes[1, 1].set(title='Routing Hop Count', xlabel='Delivery #', ylabel='Hops')
        axes[1, 1].legend();
        axes[1, 1].grid(alpha=0.3)

    plt.suptitle(f'DRLIQ Training — {num_vehicles} Vehicles', fontsize=14, fontweight='bold')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/training_{num_vehicles}v.png', dpi=150)
    plt.show()


def _plot_comparison(results: dict):
    algos = list(results.keys())
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (key, ylabel, scale) in zip(axes, [
        ('pdr', 'PDR (%)', 100),
        ('avg_delay', 'Avg Delay (ms)', 1000),
        ('avg_hops', 'Avg Hop Count', 1)
    ]):
        vals = [results[a][key] * scale for a in algos]
        bars = ax.bar(algos, vals, color=colors[:len(algos)], edgecolor='black')
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.01,
                    f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')
        ax.set_ylabel(ylabel);
        ax.set_title(ylabel)
        ax.grid(axis='y', alpha=0.3)

    plt.suptitle('Algorithm Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/comparison.png', dpi=150)
    plt.show()


def _plot_scalability(counts, data, algos):
    colors = {'DRLIQ': '#2ecc71', 'GPSR': '#3498db',
              'GreedyQoS': '#e74c3c', 'Random': '#9b59b6'}
    markers = {'DRLIQ': 'o', 'GPSR': 's', 'GreedyQoS': '^', 'Random': 'x'}

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (key, ylabel) in zip(axes, [
        ('pdr', 'PDR (%)'),
        ('delay', 'Avg Delay (ms)'),
        ('hops', 'Avg Hop Count')
    ]):
        for a in algos:
            ax.plot(counts, data[a][key],
                    marker=markers[a], color=colors[a],
                    linewidth=2, markersize=7, label=a)
        ax.set_xlabel('Number of Vehicles');
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel);
        ax.legend();
        ax.grid(alpha=0.3)

    plt.suptitle('Scalability Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/scalability.png', dpi=150)
    plt.show()


# ══════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("DRLIQ — Deep Reinforcement Learning for VANET Routing")
    print("=" * 60)

    # 1. آموزش اصلی
    agent, env, metrics = train_drliq(num_vehicles=30, verbose=True)
    _plot_training(metrics, 30)

    # 2. مقایسه الگوریتم‌ها
    print("\n=== Algorithm Comparison ===")
    results = compare_algorithms(agent, env, n_ep=200)
    _plot_comparison(results)

    # 3. آزمایش مقیاس‌پذیری
    print("\n=== Scalability Experiment ===")
    scalability_experiment()

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
