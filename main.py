"""
Main training script for DRLIQ Algorithm - Corrected Version
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from datetime import datetime

from vanet_env import VANETEnvironment
from dqn_agent import DQNAgent
from config import TRAINING_CONFIG, DRL_CONFIG, VEHICLE_CONFIG


def train_drliq(num_episodes=None, num_vehicles=None, verbose=True):
    """Train DRLIQ agent"""
    if num_episodes is None:
        num_episodes = TRAINING_CONFIG['num_episodes']
    if num_vehicles is None:
        num_vehicles = VEHICLE_CONFIG['num_vehicles']

    print("=" * 60)
    print("DRLIQ Training - Deep Reinforcement Learning for VANETs")
    print("=" * 60)
    print(f"Number of vehicles: {num_vehicles}")
    print(f"Number of episodes: {num_episodes}")
    print("=" * 60)

    env = VANETEnvironment(num_vehicles=num_vehicles)

    state_dim = env.observation_dim
    action_dim = env.action_dim
    agent = DQNAgent(state_dim, action_dim)

    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print("=" * 60)

    # Metrics
    episode_rewards = []
    episode_successes = []
    episode_delays = []
    episode_hops = []
    avg_rewards = []

    best_success_rate = 0

    for episode in tqdm(range(num_episodes), desc="Training"):
        state = env.reset()
        total_reward = 0
        done = False
        info = {'success': False}

        while not done:
            valid_actions = list(range(len(env.current_neighbors)))

            if len(valid_actions) == 0:
                info = {'success': False, 'reason': 'no_neighbors', 'hops': 0, 'delay': 0}
                break

            action = agent.select_action(state, valid_actions)
            next_state, reward, done, info = env.step(action)

            agent.store_transition(state, action, reward, next_state, done)
            agent.update()
            agent.soft_update_target()

            state = next_state
            total_reward += reward

        agent.decay_epsilon()

        # Record metrics
        episode_rewards.append(total_reward)
        episode_successes.append(1 if info.get('success', False) else 0)

        if info.get('success', False):
            episode_delays.append(info.get('delay', 0))
            episode_hops.append(info.get('hops', 0))

        window = min(100, len(episode_rewards))
        avg_reward = np.mean(episode_rewards[-window:])
        avg_rewards.append(avg_reward)

        # Print progress
        if verbose and (episode + 1) % 100 == 0:
            success_rate = np.mean(episode_successes[-window:])
            avg_delay = np.mean(episode_delays[-window:]) if len(episode_delays) >= window else (np.mean(episode_delays) if episode_delays else 0)
            avg_hop = np.mean(episode_hops[-window:]) if len(episode_hops) >= window else (np.mean(episode_hops) if episode_hops else 0)

            print(f"\nEpisode {episode + 1}/{num_episodes}")
            print(f"  Avg Reward: {avg_reward:.2f}")
            print(f"  Success Rate (PDR): {success_rate:.2%}")
            print(f"  Avg Delay: {avg_delay*1000:.2f} ms")
            print(f"  Avg Hops: {avg_hop:.1f}")
            print(f"  Epsilon: {agent.epsilon:.4f}")

            if success_rate > best_success_rate:
                best_success_rate = success_rate
                agent.save('models/best_model.pth')

    # Save final model
    os.makedirs('models', exist_ok=True)
    agent.save(f'models/drliq_final.pth')

    # Plot results
    plot_training_results(episode_rewards, avg_rewards, episode_successes, episode_delays, episode_hops)

    return agent, env, {
        'rewards': episode_rewards,
        'avg_rewards': avg_rewards,
        'successes': episode_successes,
        'delays': episode_delays,
        'hops': episode_hops
    }


def plot_training_results(rewards, avg_rewards, successes, delays, hops):
    """Plot training results"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Rewards
    axes[0, 0].plot(rewards, alpha=0.3, color='blue', label='Episode')
    axes[0, 0].plot(avg_rewards, color='red', linewidth=2, label='Average (100 ep)')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Training Rewards')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Success Rate (PDR)
    window = 100
    success_rate = []
    for i in range(len(successes)):
        start = max(0, i - window + 1)
        success_rate.append(np.mean(successes[start:i+1]))

    axes[0, 1].plot(success_rate, color='green', linewidth=2)
    axes[0, 1].axhline(y=0.85, color='red', linestyle='--', label='Target (85%)')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('PDR')
    axes[0, 1].set_title('Packet Delivery Ratio')
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Delay
    if delays:
        delay_ms = [d * 1000 for d in delays]
        axes[1, 0].plot(delay_ms, alpha=0.5, color='orange')
        # Moving average
        if len(delay_ms) > 10:
            ma = np.convolve(delay_ms, np.ones(10)/10, mode='valid')
            axes[1, 0].plot(range(9, len(delay_ms)), ma, color='red', linewidth=2)
    axes[1, 0].set_xlabel('Successful Delivery')
    axes[1, 0].set_ylabel('Delay (ms)')
    axes[1, 0].set_title('End-to-End Delay')
    axes[1, 0].grid(True, alpha=0.3)

    # Hop Count
    if hops:
        axes[1, 1].plot(hops, alpha=0.5, color='purple')
        if len(hops) > 10:
            ma = np.convolve(hops, np.ones(10)/10, mode='valid')
            axes[1, 1].plot(range(9, len(hops)), ma, color='red', linewidth=2)
    axes[1, 1].set_xlabel('Successful Delivery')
    axes[1, 1].set_ylabel('Hop Count')
    axes[1, 1].set_title('Routing Hop Count')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/training_results.png', dpi=150)
    plt.show()


def evaluate_agent(agent, env, num_episodes=200):
    """Evaluate trained agent"""
    print("\n" + "=" * 60)
    print("Evaluating DRLIQ Agent")
    print("=" * 60)

    original_epsilon = agent.epsilon
    agent.epsilon = 0.05  # Small exploration for robustness

    successes = 0
    total_delays = []
    total_hops = []

    for _ in tqdm(range(num_episodes), desc="Evaluating"):
        state = env.reset()
        done = False
        info = {'success': False}

        while not done:
            valid_actions = list(range(len(env.current_neighbors)))
            if len(valid_actions) == 0:
                break

            action = agent.select_action(state, valid_actions)
            state, _, done, info = env.step(action)

        if info.get('success', False):
            successes += 1
            total_delays.append(info.get('delay', 0))
            total_hops.append(info.get('hops', 0))

    agent.epsilon = original_epsilon

    pdr = successes / num_episodes
    avg_delay = np.mean(total_delays) if total_delays else 0
    avg_hops = np.mean(total_hops) if total_hops else 0

    print(f"\nResults (DRLIQ):")
    print(f"  PDR: {pdr:.2%}")
    print(f"  Avg Delay: {avg_delay*1000:.2f} ms")
    print(f"  Avg Hops: {avg_hops:.2f}")

    return {'pdr': pdr, 'avg_delay': avg_delay, 'avg_hops': avg_hops}


def compare_algorithms(agent, env, num_episodes=200):
    """Compare DRLIQ with baselines"""
    print("\n" + "=" * 60)
    print("Comparing Algorithms")
    print("=" * 60)

    results = {}

    # DRLIQ
    print("\nEvaluating DRLIQ...")
    results['DRLIQ'] = evaluate_algorithm(env, num_episodes,
        lambda s, va: agent.select_action(s, va))

    # Random
    print("\nEvaluating Random...")
    results['Random'] = evaluate_algorithm(env, num_episodes,
        lambda s, va: np.random.choice(va) if va else 0)

    # Greedy
    print("\nEvaluating Greedy...")
    def greedy_action(state, valid_actions):
        if not valid_actions:
            return 0
        # First valid action (neighbors sorted by distance to dest)
        return valid_actions[0]
    results['Greedy'] = evaluate_algorithm(env, num_episodes, greedy_action)

    # GPSR-like
    print("\nEvaluating GPSR...")
    def gpsr_action(state, valid_actions):
        if not valid_actions:
            return 0
        # Select closest to destination
        return valid_actions[0]  # Already sorted
    results['GPSR'] = evaluate_algorithm(env, num_episodes, gpsr_action)

    # Print comparison
    print("\n" + "=" * 60)
    print(f"{'Algorithm':<12} {'PDR':<10} {'Delay (ms)':<15} {'Hops':<10}")
    print("-" * 50)
    for algo, res in results.items():
        print(f"{algo:<12} {res['pdr']:.2%}     {res['avg_delay']*1000:.2f}          {res['avg_hops']:.2f}")

    # Plot comparison
    plot_comparison(results)

    return results


def evaluate_algorithm(env, num_episodes, action_fn):
    """Evaluate a single algorithm"""
    successes = 0
    delays = []
    hops = []

    for _ in range(num_episodes):
        state = env.reset()
        done = False
        info = {'success': False}

        while not done:
            valid_actions = list(range(len(env.current_neighbors)))
            if not valid_actions:
                break
            action = action_fn(state, valid_actions)
            state, _, done, info = env.step(action)

        if info.get('success', False):
            successes += 1
            delays.append(info.get('delay', 0))
            hops.append(info.get('hops', 0))

    return {
        'pdr': successes / num_episodes,
        'avg_delay': np.mean(delays) if delays else 0,
        'avg_hops': np.mean(hops) if hops else 0
    }


def plot_comparison(results):
    """Plot algorithm comparison"""
    algorithms = list(results.keys())
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # PDR
    pdrs = [results[a]['pdr'] * 100 for a in algorithms]
    bars = axes[0].bar(algorithms, pdrs, color=colors, edgecolor='black')
    axes[0].set_ylabel('PDR (%)')
    axes[0].set_title('Packet Delivery Ratio')
    axes[0].set_ylim([0, 100])
    for bar, val in zip(bars, pdrs):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.1f}%', ha='center', fontweight='bold')

    # Delay
    delays = [results[a]['avg_delay'] * 1000 for a in algorithms]
    bars = axes[1].bar(algorithms, delays, color=colors, edgecolor='black')
    axes[1].set_ylabel('Delay (ms)')
    axes[1].set_title('Average End-to-End Delay')
    for bar, val in zip(bars, delays):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{val:.2f}', ha='center', fontweight='bold')

    # Hops
    hops_list = [results[a]['avg_hops'] for a in algorithms]
    bars = axes[2].bar(algorithms, hops_list, color=colors, edgecolor='black')
    axes[2].set_ylabel('Hop Count')
    axes[2].set_title('Average Hop Count')
    for bar, val in zip(bars, hops_list):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{val:.2f}', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('results/algorithm_comparison.png', dpi=150)
    plt.show()


def main():
    """Main function"""
    print("\n" + "=" * 60)
    print("DRLIQ: Deep Reinforcement Learning for VANET Routing")
    print("=" * 60)

    # Train
    agent, env, metrics = train_drliq(
        num_episodes=1000,
        num_vehicles=30,
        verbose=True
    )

    # Evaluate
    eval_results = evaluate_agent(agent, env, num_episodes=200)

    # Compare
    comparison = compare_algorithms(agent, env, num_episodes=200)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)

    return agent, env, metrics, comparison


if __name__ == "__main__":
    main()