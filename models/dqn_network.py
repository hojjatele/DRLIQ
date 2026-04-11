# ============================================
# dqn_network.py - شبکه عصبی عمیق
# ============================================

import numpy as np


class DQNNetwork:
    """شبکه عصبی عمیق برای تخمین تابع Q"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # مقداردهی اولیه وزن‌ها با Xavier initialization
        self.W1 = np.random.randn(state_dim, hidden_dim) * np.sqrt(2.0 / state_dim)
        self.b1 = np.zeros(hidden_dim)

        self.W2 = np.random.randn(hidden_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(hidden_dim)

        self.W3 = np.random.randn(hidden_dim, action_dim) * np.sqrt(2.0 / hidden_dim)
        self.b3 = np.zeros(action_dim)

    def relu(self, x):
        """تابع فعال‌سازی ReLU"""
        return np.maximum(0, x)

    def relu_derivative(self, x):
        """مشتق تابع ReLU"""
        return (x > 0).astype(float)

    def forward(self, state):
        """پاس رو به جلو"""
        # لایه اول
        self.z1 = np.dot(state, self.W1) + self.b1
        self.a1 = self.relu(self.z1)

        # لایه دوم
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.relu(self.z2)

        # لایه خروجی
        self.z3 = np.dot(self.a2, self.W3) + self.b3

        return self.z3

    def predict(self, state):
        """پیش‌بینی مقادیر Q"""
        if state.ndim == 1:
            state = state.reshape(1, -1)
        return self.forward(state)

    def backward(self, state, action, target, learning_rate):
        """پاس رو به عقب و به‌روزرسانی وزن‌ها"""
        if state.ndim == 1:
            state = state.reshape(1, -1)

        # پاس رو به جلو
        q_values = self.forward(state)

        # محاسبه خطا
        error = np.zeros_like(q_values)
        error[0, action] = q_values[0, action] - target

        # گرادیان لایه خروجی
        dW3 = np.dot(self.a2.T, error)
        db3 = np.sum(error, axis=0)

        # گرادیان لایه دوم
        delta2 = np.dot(error, self.W3.T) * self.relu_derivative(self.z2)
        dW2 = np.dot(self.a1.T, delta2)
        db2 = np.sum(delta2, axis=0)

        # گرادیان لایه اول
        delta1 = np.dot(delta2, self.W2.T) * self.relu_derivative(self.z1)
        dW1 = np.dot(state.T, delta1)
        db1 = np.sum(delta1, axis=0)

        # به‌روزرسانی وزن‌ها - فرمول (17) مقاله
        self.W3 -= learning_rate * dW3
        self.b3 -= learning_rate * db3
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        return np.mean(error ** 2)

    def copy_weights_from(self, other_network, tau=1.0):
        """
        کپی وزن‌ها از شبکه دیگر - فرمول (18) مقاله
        θ'_new = τ*θ + (1-τ)*θ'
        """
        self.W1 = tau * other_network.W1 + (1 - tau) * self.W1
        self.b1 = tau * other_network.b1 + (1 - tau) * self.b1
        self.W2 = tau * other_network.W2 + (1 - tau) * self.W2
        self.b2 = tau * other_network.b2 + (1 - tau) * self.b2
        self.W3 = tau * other_network.W3 + (1 - tau) * self.W3
        self.b3 = tau * other_network.b3 + (1 - tau) * self.b3

