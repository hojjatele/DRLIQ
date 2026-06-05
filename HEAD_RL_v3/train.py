"""
train.py — حلقه‌ی آموزش HEAD-RL / نسخه‌های Ablation
====================================================
آموزش عامل و ثبت تاریخچه‌ی کامل برای رسم نمودارهای همگرایی.
"""
import time
import numpy as np
from config import TRAINING_CONFIG, ABLATION_PROFILES, DRL_CONFIG
from vanet_env import VANETEnvironment
from dqn_agent import DQNAgent
from baselines import evaluate_policy, make_rl_policy


def train_agent(profile_name='HEAD-RL', num_vehicles=30, num_episodes=None,
                verbose=True, eval_every=None):
    """آموزش یک عامل با پروفایلِ ویژگیِ مشخص و بازگرداندن تاریخچه."""
    features = ABLATION_PROFILES[profile_name]
    num_episodes = num_episodes or TRAINING_CONFIG['num_episodes']
    eval_every = eval_every or TRAINING_CONFIG['print_every']

    env = VANETEnvironment(num_vehicles=num_vehicles, features=features)
    agent = DQNAgent(env.observation_dim, env.action_dim,
                     adaptive=features['adaptive'])

    hist = {'rewards': [], 'avg_rewards': [], 'pdr': [], 'delay': [],
            'hops': [], 'loss': [], 'eps': [], 'gamma': [], 'eval_ep': []}
    t0 = time.time()

    for ep in range(1, num_episodes + 1):
        state = env.reset()
        total_r, done = 0.0, False
        while not done:
            n_v = max(len(env.current_neighbors), 1)
            a = agent.select_action(state, n_v)
            ns, r, done, _ = env.step(a)
            agent.store(state, a, r, ns, float(done))
            for _ in range(DRL_CONFIG.get('updates_per_step', 1)):
                loss = agent.train_step()
            state = ns
            total_r += r
        agent.decay_epsilon()
        if ep % 10 == 0:
            agent.update_adaptive_params()

        hist['rewards'].append(total_r)
        hist['avg_rewards'].append(float(np.mean(hist['rewards'][-100:])))

        if ep % eval_every == 0:
            res = evaluate_policy(env, make_rl_policy(agent), n_eval=60,
                                  seed_base=TRAINING_CONFIG['eval_seed_base'],
                                  agent=agent)
            hist['pdr'].append(res['pdr'])
            hist['delay'].append(res['delay'])
            hist['hops'].append(res['hops'])
            hist['loss'].append(agent.last_loss)
            hist['eps'].append(agent.epsilon)
            hist['gamma'].append(agent.gamma)
            hist['eval_ep'].append(ep)
            if verbose:
                print(f" [{profile_name:9s}] Ep {ep:4d}"
                      f"  AvgR={hist['avg_rewards'][-1]:6.2f}"
                      f"  PDR={res['pdr']*100:5.1f}%"
                      f"  Delay={res['delay']:.2f}ms"
                      f"  Hops={res['hops']:.1f}"
                      f"  ε={agent.epsilon:.3f}")

    if verbose:
        print(f"   ⏱ {profile_name}: {(time.time()-t0)/60:.1f} min")
    return agent, env, hist
