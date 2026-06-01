"""
main.py — HEAD-RL v3
"""
import numpy as np
import matplotlib.pyplot as plt
import os, time, warnings
warnings.filterwarnings('ignore')

from config import TRAINING_CONFIG, SCALABILITY_CONFIG, DRL_CONFIG, VEHICLE_CONFIG
from vanet_env import VANETEnvironment
from dqn_agent  import DQNAgent


# ═══ الگوریتم‌های مقایسه ═══════════════════════════════════════
def gpsr_routing(env):
    delivered = 0; delays = []; hops = []
    for _ in range(TRAINING_CONFIG['eval_episodes']):
        env.reset()
        cur = env.current_node; dst = env.destination
        h = 0; d = 0.0; done = False
        while not done and h < 20:
            nbrs = [n for n in cur.neighbors if n.id not in env.visited_nodes]
            if not nbrs: break
            best = min(nbrs, key=lambda n: np.linalg.norm(
                np.array(n.position) - np.array(dst.position)))
            env.visited_nodes.add(best.id)
            d += env.metrics_calc.calculate_delay(cur, best)
            h += 1
            if best.id == dst.id: delivered += 1; done = True
            cur = best
        if h > 0: delays.append(d); hops.append(h)
    return delivered / TRAINING_CONFIG['eval_episodes'], np.mean(delays)*1000 if delays else 0, np.mean(hops) if hops else 0


def greedy_qos_routing(env):
    delivered = 0; delays = []; hops = []
    for _ in range(TRAINING_CONFIG['eval_episodes']):
        env.reset()
        cur = env.current_node; dst = env.destination
        h = 0; d = 0.0; done = False
        while not done and h < 20:
            nbrs = [n for n in cur.neighbors if n.id not in env.visited_nodes]
            if not nbrs: break
            best = None; best_r = -1e9
            for n in nbrs:
                P  = env.metrics_calc.calculate_interruption_probability(cur, n)
                L  = env.metrics_calc.calculate_network_load(cur, n)
                R  = env.metrics_calc.calculate_transmission_rate(cur, n)
                Pe = env.metrics_calc.calculate_error_rate(cur, n)
                sc = 0.3*(1-P)+0.3*(1-L)+0.2*(R/env.metrics_calc._R_max)+0.2*(1-Pe)
                if sc > best_r: best_r = sc; best = n
            env.visited_nodes.add(best.id)
            d += env.metrics_calc.calculate_delay(cur, best)
            h += 1
            if best.id == dst.id: delivered += 1; done = True
            cur = best
        if h > 0: delays.append(d); hops.append(h)
    return delivered / TRAINING_CONFIG['eval_episodes'], np.mean(delays)*1000 if delays else 0, np.mean(hops) if hops else 0


def random_routing(env):
    delivered = 0; delays = []; hops = []
    for _ in range(TRAINING_CONFIG['eval_episodes']):
        env.reset()
        cur = env.current_node; dst = env.destination
        h = 0; d = 0.0; done = False
        while not done and h < 20:
            nbrs = [n for n in cur.neighbors if n.id not in env.visited_nodes]
            if not nbrs: break
            best = np.random.choice(nbrs)
            env.visited_nodes.add(best.id)
            d += env.metrics_calc.calculate_delay(cur, best)
            h += 1
            if best.id == dst.id: delivered += 1; done = True
            cur = best
        if h > 0: delays.append(d); hops.append(h)
    return delivered / TRAINING_CONFIG['eval_episodes'], np.mean(delays)*1000 if delays else 0, np.mean(hops) if hops else 0


# ═══ ارزیابی HEAD-RL ═══════════════════════════════════════════
def evaluate_agent(agent, env, n_eval: int = None):
    n_eval = n_eval or TRAINING_CONFIG['eval_episodes']
    eps_bak = agent.epsilon; agent.epsilon = 0.0
    delivered = 0; delays = []; hops = []
    for _ in range(n_eval):
        state = env.reset(); done = False
        while not done:
            n_v   = max(len(env.current_neighbors), 1)
            act   = agent.select_action(state, n_v)
            state, _, done, info = env.step(act)
        if info['success']:
            delivered += 1
            delays.append(info['delay']); hops.append(info['hops'])
    agent.epsilon = eps_bak
    return (delivered / n_eval,
            np.mean(delays)*1000 if delays else 0.0,
            np.mean(hops) if hops else 0.0)


# ═══ آموزش اصلی HEAD-RL v3 ════════════════════════════════════
def train_headrl(num_vehicles: int = 30, verbose: bool = True):
    env   = VANETEnvironment(num_vehicles=num_vehicles)
    agent = DQNAgent(env.observation_dim, env.action_dim)

    num_ep = TRAINING_CONFIG['num_episodes']
    ep_rw  = []; pdr_hist = []
    start  = time.time()

    for ep in range(1, num_ep + 1):
        state = env.reset(); ep_reward = 0.0; done = False
        while not done:
            n_v = max(len(env.current_neighbors), 1)
            act = agent.select_action(state, n_v)
            ns, r, done, _ = env.step(act)
            agent.store(state, act, r, ns, float(done))
            agent.train_step()
            state = ns; ep_reward += r
        ep_rw.append(ep_reward)

        # ← v3: Exponential decay
        agent.decay_epsilon()

        if ep % 10 == 0:
            agent.update_adaptive_params()

        if ep % 100 == 0:
            pdr, delay, h = evaluate_agent(agent, env, n_eval=50)
            pdr_hist.append(pdr)
            if verbose:
                avg100 = np.mean(ep_rw[-100:])
                print(f" Ep {ep:4d}  AvgR={avg100:6.2f}"
                      f"  PDR={pdr*100:5.2f}%"
                      f"  Delay={delay:.1f}ms"
                      f"  Hops={h:.1f}"
                      f"  ε={agent.epsilon:.3f}"
                      f"  γ={agent._gamma:.4f}")

    if verbose:
        print(f"\n آموزش کامل: {(time.time()-start)/60:.1f} دقیقه")
    return agent, env, ep_rw


# ═══ رسم نمودارها ══════════════════════════════════════════════
def plot_training(ep_rewards, title="HEAD-RL v3 Training — 30 Vehicles"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    # Reward
    ax = axes[0][0]
    ax.plot(ep_rewards, alpha=0.2, color='steelblue', lw=0.5, label='Episode')
    w = 100
    if len(ep_rewards) >= w:
        ma = np.convolve(ep_rewards, np.ones(w)/w, mode='valid')
        ax.plot(range(w-1, len(ep_rewards)), ma, color='crimson', lw=1.8, label=f'Avg-{w}')
    ax.set_xlabel('Episode'); ax.set_ylabel('Reward')
    ax.set_title('Training Rewards'); ax.legend(); ax.grid(alpha=0.3)

    # Reward distribution
    ax = axes[0][1]
    ax.hist(ep_rewards, bins=50, color='steelblue', alpha=0.7, edgecolor='white')
    ax.axvline(np.mean(ep_rewards), color='crimson', lw=2,
               label=f'Mean={np.mean(ep_rewards):.1f}')
    ax.set_xlabel('Reward'); ax.set_ylabel('Count')
    ax.set_title('Reward Distribution'); ax.legend(); ax.grid(alpha=0.3)

    # ε decay
    ax = axes[1][0]
    eps_vals = [max(0.05, 1.0 * (0.9975**ep)) for ep in range(len(ep_rewards))]
    ax.plot(eps_vals, color='darkorange', lw=1.5)
    ax.set_xlabel('Episode'); ax.set_ylabel('ε')
    ax.set_title('Epsilon Decay (Exponential)'); ax.grid(alpha=0.3)

    # Rolling reward
    ax = axes[1][1]
    if len(ep_rewards) >= 50:
        ma50 = np.convolve(ep_rewards, np.ones(50)/50, mode='valid')
        ax.plot(range(49, len(ep_rewards)), ma50, color='purple', lw=1.5, label='MA-50')
    ax.set_xlabel('Episode'); ax.set_ylabel('Reward')
    ax.set_title('Smoothed Reward (MA-50)'); ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('Figure_Training_v3.png', dpi=130, bbox_inches='tight')
    plt.show(); plt.close()


def plot_comparison(results: dict, title="Algorithm Comparison — HEAD-RL v3"):
    algos  = list(results.keys())
    pdrs   = [results[a][0]*100 for a in algos]
    delays = [results[a][1]     for a in algos]
    hops   = [results[a][2]     for a in algos]
    colors = ['#2ecc71','#3498db','#e74c3c','#9b59b6','#f39c12']

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title, fontsize=13, fontweight='bold')
    for ax, vals, lbl in zip(axes,
            [pdrs, delays, hops],
            ['PDR (%)', 'Avg Delay (ms)', 'Avg Hop Count']):
        bars = ax.bar(algos, vals, color=colors[:len(algos)], width=0.5, edgecolor='white')
        ax.bar_label(bars, fmt='%.2f', padding=3)
        ax.set_ylabel(lbl); ax.set_title(lbl)
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', labelrotation=15)
    plt.tight_layout()
    plt.savefig('Figure_Comparison_v3.png', dpi=130, bbox_inches='tight')
    plt.show(); plt.close()


def plot_scalability(sc_results: dict):
    counts = SCALABILITY_CONFIG['vehicle_counts']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Scalability Analysis — HEAD-RL v3', fontsize=13, fontweight='bold')
    styles = {'HEAD-RL v3': ('o','#2ecc71',2.0),
              'GPSR':       ('s','#3498db',1.5),
              'GreedyQoS':  ('D','#e74c3c',1.5),
              'Random':     ('x','#9b59b6',1.5)}
    for ax, key, ylabel in zip(axes,
            ['pdr','delay','hops'],
            ['PDR (%)', 'Avg Delay (ms)', 'Avg Hop Count']):
        for algo, (mk, cl, lw) in styles.items():
            if algo in sc_results:
                vals = [sc_results[algo][n][0 if key=='pdr' else 1 if key=='delay' else 2]
                        for n in counts]
                if key == 'pdr': vals = [v*100 for v in vals]
                ax.plot(counts, vals, marker=mk, color=cl, lw=lw, label=algo)
        ax.set_xlabel('Number of Vehicles')
        ax.set_ylabel(ylabel); ax.set_title(ylabel)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('Figure_Scalability_v3.png', dpi=130, bbox_inches='tight')
    plt.show(); plt.close()


# ═══ MAIN ══════════════════════════════════════════════════════
def main():
    print("=" * 62)
    print("  HEAD-RL v3  — اصلاح Delay + Reward Hacking")
    print(f"  obs_dim={DRL_CONFIG['observation_dim']}  state_dim={DRL_CONFIG['state_dim']}")
    print(f"  Clustering=ON  Fuzzy=ON  Adaptive=ON  HopPenalty=ON")
    print("=" * 62)

    agent, env, ep_rewards = train_headrl(num_vehicles=30, verbose=True)
    plot_training(ep_rewards)

    print("\n[ارزیابی نهایی 200 اپیزود...]")
    headrl_res = evaluate_agent(agent, env)
    gpsr_res   = gpsr_routing(env)
    greedy_res = greedy_qos_routing(env)
    random_res = random_routing(env)

    results = {
        'HEAD-RL v3': headrl_res,
        'GPSR':       gpsr_res,
        'GreedyQoS':  greedy_res,
        'Random':     random_res,
    }

    print(f"\n{'Algorithm':14s}  {'PDR':>8s}  {'Delay(ms)':>10s}  {'Hops':>6s}")
    print("─" * 45)
    for algo, (pdr, delay, h) in results.items():
        print(f"{algo:14s}  {pdr*100:7.2f}%  {delay:9.2f}ms  {h:5.2f}")

    plot_comparison(results)

    print("\n[مقیاس‌پذیری...]")
    sc_res = {'HEAD-RL v3': {}, 'GPSR': {}, 'GreedyQoS': {}, 'Random': {}}
    for n in SCALABILITY_CONFIG['vehicle_counts']:
        print(f"  {n} خودرو ...", end=' ', flush=True)
        sc_env = VANETEnvironment(num_vehicles=n)
        sc_ag  = DQNAgent(sc_env.observation_dim, sc_env.action_dim)
        for ep in range(SCALABILITY_CONFIG['episodes_per_count']):
            st = sc_env.reset(); done = False
            while not done:
                nv = max(len(sc_env.current_neighbors), 1)
                ac = sc_ag.select_action(st, nv)
                st, r, done, _ = sc_env.step(ac)
                sc_ag.store(st, ac, r, st, float(done))
                sc_ag.train_step()
            sc_ag.decay_epsilon()
            if ep % 10 == 0: sc_ag.update_adaptive_params()
        sc_res['HEAD-RL v3'][n] = evaluate_agent(sc_ag, sc_env,
                                    SCALABILITY_CONFIG['eval_runs'])
        sc_res['GPSR'][n]       = gpsr_routing(sc_env)
        sc_res['GreedyQoS'][n]  = greedy_qos_routing(sc_env)
        sc_res['Random'][n]     = random_routing(sc_env)
        print("✓")

    plot_scalability(sc_res)
    print("\n کار تمام شد.")


if __name__ == '__main__':
    main()
