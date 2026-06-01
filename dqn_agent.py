"""
dqn_agent.py - عامل Dueling Double DQN با Prioritized Experience Replay
اصلاحات:
  - gradient clip از 10 → 5
  - LR scheduler
  - ε از 1.0 شروع می‌شود
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
from config import DRL_CONFIG, ADAPTIVE_CONFIG

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────────────────────
class DuelingDQNetwork(nn.Module):
    """
    معماری Dueling DQN:
      Input (60) → FC(256)+BN+ReLU → FC(256)+BN+ReLU
        ├─ Value Stream:     FC(128)+ReLU → FC(1)      → V(s)
        └─ Advantage Stream: FC(128)+ReLU → FC(15)     → A(s,a)
      Q(s,a) = V(s) + A(s,a) − mean(A)
    """

    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        hl = DRL_CONFIG['hidden_layers']   # [256, 256, 128]

        self.feature = nn.Sequential(
            nn.Linear(state_dim, hl[0]), nn.ReLU(), nn.BatchNorm1d(hl[0]),
            nn.Linear(hl[0], hl[1]),    nn.ReLU(), nn.BatchNorm1d(hl[1]),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hl[1], hl[2]), nn.ReLU(),
            nn.Linear(hl[2], 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hl[1], hl[2]), nn.ReLU(),
            nn.Linear(hl[2], action_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        feat = self.feature(x)
        V    = self.value_stream(feat)
        A    = self.advantage_stream(feat)
        return V + A - A.mean(dim=1, keepdim=True)


# ──────────────────────────────────────────────────────────────
class PrioritizedReplayBuffer:
    """Prioritized Experience Replay (PER)"""

    def __init__(self, capacity: int, alpha: float = 0.6):
        self.capacity   = capacity
        self.alpha      = alpha
        self.buffer     = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos        = 0

    def push(self, state, action, reward, next_state, done):
        max_p = self.priorities.max() if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)
        self.priorities[self.pos] = max_p
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 0.4):
        n    = len(self.buffer)
        pris = self.priorities[:n] ** self.alpha
        pris /= pris.sum()
        idxs = np.random.choice(n, batch_size, p=pris, replace=False)
        weights = (n * pris[idxs]) ** (-beta)
        weights /= weights.max()
        batch = [self.buffer[i] for i in idxs]
        s, a, r, ns, d = zip(*batch)
        return (np.array(s), np.array(a), np.array(r, dtype=np.float32),
                np.array(ns), np.array(d, dtype=np.float32), idxs, weights.astype(np.float32))

    def update_priorities(self, idxs, td_errors):
        for i, td in zip(idxs, td_errors):
            self.priorities[i] = float(td) + 1e-5

    def __len__(self):
        return len(self.buffer)


# ──────────────────────────────────────────────────────────────
class DQNAgent:

    def __init__(self, state_dim: int, action_dim: int):
        self.state_dim  = state_dim
        self.action_dim = action_dim

        self.policy_net = DuelingDQNetwork(state_dim, action_dim).to(device)
        self.target_net = DuelingDQNetwork(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer  = optim.Adam(self.policy_net.parameters(),
                                     lr=DRL_CONFIG['learning_rate'])

        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=200, gamma=0.9)

        self.memory     = PrioritizedReplayBuffer(DRL_CONFIG['memory_size'])
        self.gamma      = DRL_CONFIG['gamma']
        self.epsilon    = DRL_CONFIG['epsilon_start']    # 1.0
        self.eps_end    = DRL_CONFIG['epsilon_end']
        self.eps_decay  = DRL_CONFIG['epsilon_decay']
        self.batch_size = DRL_CONFIG['batch_size']
        self.tau        = DRL_CONFIG['tau']
        self.losses     = []
        self._gamma_min = DRL_CONFIG['gamma_min']  # 0.90
        self._gamma_max = DRL_CONFIG['gamma_max']  # 0.995
        self._gamma_step = ADAPTIVE_CONFIG['gamma_step']
        self._adapt_win = ADAPTIVE_CONFIG['window']
        self._var_hi = ADAPTIVE_CONFIG['var_high_thresh']
        self._var_lo = ADAPTIVE_CONFIG['var_low_thresh']

    # ------------------------------------------------------------------
    def select_action(self, state: np.ndarray, valid_actions: list) -> int:
        if not valid_actions:
            return 0
        if np.random.random() < self.epsilon:
            return int(np.random.choice(valid_actions))
        self.policy_net.eval()
        with torch.no_grad():
            q = self.policy_net(
                torch.FloatTensor(state).unsqueeze(0).to(device)
            ).cpu().numpy()[0]
        self.policy_net.train()
        masked = np.full(self.action_dim, -1e9)
        for a in valid_actions:
            if a < len(q):
                masked[a] = q[a]
        return int(np.argmax(masked))

    # ------------------------------------------------------------------
    def update(self):
        if len(self.memory) < self.batch_size:
            return None
        s, a, r, ns, d, idxs, ws = self.memory.sample(self.batch_size)
        S  = torch.FloatTensor(s).to(device)
        A  = torch.LongTensor(a).to(device)
        R  = torch.FloatTensor(r).to(device)
        NS = torch.FloatTensor(ns).to(device)
        D  = torch.FloatTensor(d).to(device)
        W  = torch.FloatTensor(ws).to(device)

        cur_q = self.policy_net(S).gather(1, A.unsqueeze(1))

        # Double DQN target
        with torch.no_grad():
            next_a  = self.policy_net(NS).argmax(1, keepdim=True)
            next_q  = self.target_net(NS).gather(1, next_a)
            target  = R.unsqueeze(1) + self.gamma * next_q * (1 - D.unsqueeze(1))

        td_errors = torch.abs(cur_q - target).detach().cpu().numpy().flatten()
        loss = (W.unsqueeze(1) * F.smooth_l1_loss(cur_q, target, reduction='none')).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()
        self.memory.update_priorities(idxs, td_errors)
        self.losses.append(loss.item())
        self.scheduler.step()
        return loss.item()

    def soft_update(self):
        for tp, pp in zip(self.target_net.parameters(),
                          self.policy_net.parameters()):
            tp.data.copy_(self.tau * pp.data + (1 - self.tau) * tp.data)

    def decay_epsilon(self):
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)

    def save(self, path: str):
        torch.save({'policy': self.policy_net.state_dict(),
                    'target': self.target_net.state_dict(),
                    'optim':  self.optimizer.state_dict(),
                    'eps':    self.epsilon}, path)

    def load(self, path: str):
        ck = torch.load(path, map_location=device)
        self.policy_net.load_state_dict(ck['policy'])
        self.target_net.load_state_dict(ck['target'])
        self.optimizer.load_state_dict(ck['optim'])
        self.epsilon = ck['eps']


    def update_adaptive_params(self, recent_rewards: list):
        """
        تنظیم خودکار gamma بر اساس پایداری محیط
        واریانس بالا = محیط ناپایدار → gamma کاهش (کوتاه‌مدت)
        واریانس پایین = محیط پایدار  → gamma افزایش (بلندمدت)
        """
        if len(recent_rewards) < self._adapt_win:
            return
        variance = float(np.var(recent_rewards[-self._adapt_win:]))

        if variance > self._var_hi:
            self.gamma = max(self._gamma_min, self.gamma - self._gamma_step)
        elif variance < self._var_lo:
            self.gamma = min(self._gamma_max, self.gamma + self._gamma_step)
