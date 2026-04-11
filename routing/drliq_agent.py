# ============================================
# drliq_agent.py - عامل DRLIQ
# ============================================

import numpy as np
from dqn_network import DQNNetwork
from replay_buffer import ReplayBuffer
from config import Config


class DRLIQAgent:
    """عامل یادگیری تقویتی عمیق DRLIQ"""

    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim

        # شبکه‌های Q
        self.q_network = DQNNetwork(state_dim, action_dim, Config.HIDDEN_DIM)
        self.target_network = DQNNetwork(state_dim, action_dim, Config.HIDDEN_DIM)
        self.target_network.copy_weights_from(self.q_network)

        # بافر تجربه
        self.replay_buffer = ReplayBuffer(Config.BUFFER_SIZE)

        # پارامترهای یادگیری
        self.learning_rate = Config.LEARNING_RATE
        self.gamma = Config.GAMMA
        self.epsilon = Config.EPSILON_START

        # شمارنده به‌روزرسانی
        self.update_counter = 0

    def select_action(self, state, valid_actions=None):
        """
        انتخاب اقدام با استراتژی ε-greedy
        """
        if valid_actions is None or len(valid_actions) == 0:
            return np.random.randint(0, self.action_dim)

        if np.random.random() < self.epsilon:
            # اکتشاف - انتخاب تصادفی
            return np.random.choice(valid_actions)
        else:
            # بهره‌برداری - انتخاب بهترین اقدام
            q_values = self.q_network.predict(state)[0]

            # فقط اقدامات معتبر را در نظر بگیر
            valid_q = {a: q_values[a] for a in valid_actions if a < len(q_values)}

            if len(valid_q) == 0:
                return np.random.choice(valid_actions)

            return max(valid_q, key=valid_q.get)

    def store_experience(self, state, action, reward, next_state, done):
        """ذخیره تجربه در بافر"""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train(self):
        """
        آموزش عامل با استفاده از تجربیات ذخیره شده
        فرمول (15) و (16) مقاله
        """
        if len(self.replay_buffer) < Config.BATCH_SIZE:
            return 0

        # نمونه‌برداری از بافر
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            Config.BATCH_SIZE)

        total_loss = 0

        for i in range(len(states)):
            state = states[i]
            action = actions[i]
            reward = rewards[i]
            next_state = next_states[i]
            done = dones[i]

            # محاسبه Q هدف - فرمول (15)
            if done:
                target = reward
            else:
                next_q_values = self.target_network.predict(next_state)[0]
                target = reward + self.gamma * np.max(next_q_values)

            # به‌روزرسانی شبکه - فرمول (16) و (17)
            loss = self.q_network.backward(state, action, target, self.learning_rate)
            total_loss += loss

        # به‌روزرسانی شبکه هدف - فرمول (18)
        self.update_counter += 1
        if self.update_counter % Config.TARGET_UPDATE_FREQ == 0:
            self.target_network.copy_weights_from(self.q_network, tau=0.01)

        # کاهش epsilon
        self.epsilon = max(Config.EPSILON_END,
                           self.epsilon * Config.EPSILON_DECAY)

        return total_loss / len(states)