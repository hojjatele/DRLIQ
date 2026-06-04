"""
dqn_agent.py — HEAD-RL (بازطراحی‌شده)
======================================
عامل Double-DQN با:
  • شبکه‌ی با LayerNorm برای پایداری
  • Double-DQN برای کاهش بیش‌برآورد Q
  • Soft target update
  • Warmup (جمع‌آوری تجربه پیش از شروع یادگیری)
  • Epsilon decay نمایی + Adaptive γ/lr بر اساس واریانس پاداش
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from config import DRL_CONFIG, ADAPTIVE_CONFIG


class DQNNetwork(nn.Module):
    """
    معماریِ امتیازدهِ مشترکِ هر-همسایه (Shared per-neighbor scorer).

    به‌جای یک MLP روی بردار تختِ (max_neighbors × state_dim)، یک شبکه‌ی کوچکِ
    *مشترک* روی ویژگی‌های هر همسایه اعمال و یک امتیاز (Q) تولید می‌کند. این
    معماری permutation-equivariant است و دقیقاً ساختار مسئله (انتخاب از میان
    همسایه‌ها بر اساس کیفیتشان) را منعکس می‌کند؛ بنابراین بسیار نمونه-کارآمدتر
    یاد می‌گیرد و به سیاست بهینه نزدیک می‌شود.

    اسلات‌های خالی (ویژگیِ کاملاً صفر) با ماسکِ -inf حذف می‌شوند.
    """
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.n_slots = output_dim
        self.fdim = input_dim // output_dim
        h1, h2 = 128, 128
        self.scorer = nn.Sequential(
            nn.Linear(self.fdim, h1), nn.LayerNorm(h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.LayerNorm(h2), nn.ReLU(),
            nn.Linear(h2, h2 // 2), nn.LayerNorm(h2 // 2), nn.ReLU(),
            nn.Linear(h2 // 2, 1),
        )

    def forward(self, x):
        b = x.shape[0]
        f = x.view(b, self.n_slots, self.fdim)
        q = self.scorer(f).squeeze(-1)            # (b, n_slots)
        pad = (f.abs().sum(dim=-1) == 0)          # اسلات‌های خالی
        q = q.masked_fill(pad, -1e9)
        return q


class DQNAgent:

    def __init__(self, obs_dim: int, action_dim: int, adaptive: bool = True):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.adaptive = adaptive and ADAPTIVE_CONFIG['enabled']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.policy_net = DQNNetwork(obs_dim, action_dim).to(self.device)
        self.target_net = DQNNetwork(obs_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self._lr = DRL_CONFIG['learning_rate']
        self.optimizer = optim.AdamW(self.policy_net.parameters(),
                                     lr=self._lr, weight_decay=1e-4)

        self.memory   = deque(maxlen=DRL_CONFIG['memory_size'])
        self.batch_sz = DRL_CONFIG['batch_size']
        self.tau      = DRL_CONFIG['tau']
        self.warmup   = DRL_CONFIG['warmup_steps']
        self.double   = DRL_CONFIG['double_dqn']

        self.epsilon   = DRL_CONFIG['epsilon_start']
        self.eps_end   = DRL_CONFIG['epsilon_end']
        self.eps_decay = DRL_CONFIG['epsilon_decay']

        self._gamma     = DRL_CONFIG['gamma']
        self._gamma_min = DRL_CONFIG['gamma_min']
        self._gamma_max = DRL_CONFIG['gamma_max']

        self._reward_buf = deque(maxlen=ADAPTIVE_CONFIG['window'])
        self.update_count = 0
        self.last_loss = 0.0

    # ── انتخاب کنش (ε-greedy روی همسایگان معتبر) ──────────────
    def select_action(self, state, n_valid: int = None) -> int:
        n_valid = max(n_valid or self.action_dim, 1)
        if np.random.random() < self.epsilon:
            return int(np.random.randint(0, n_valid))
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.policy_net(s).squeeze(0).cpu().numpy()
        return int(np.argmax(q[:n_valid]))

    def store(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, done))
        self._reward_buf.append(r)

    # ── یک گام یادگیری ────────────────────────────────────────
    def train_step(self) -> float:
        if len(self.memory) < max(self.batch_sz, self.warmup):
            return 0.0
        batch = random.sample(self.memory, self.batch_sz)
        s, a, r, s2, d = zip(*batch)
        S  = torch.FloatTensor(np.array(s)).to(self.device)
        A  = torch.LongTensor(a).unsqueeze(1).to(self.device)
        R  = torch.FloatTensor(r).to(self.device)
        S2 = torch.FloatTensor(np.array(s2)).to(self.device)
        D  = torch.FloatTensor(d).to(self.device)

        q_curr = self.policy_net(S).gather(1, A).squeeze(1)
        with torch.no_grad():
            if self.double:
                a2 = self.policy_net(S2).argmax(1, keepdim=True)
                q_nx = self.target_net(S2).gather(1, a2).squeeze(1)
            else:
                q_nx = self.target_net(S2).max(1)[0]
            q_tg = R + self._gamma * q_nx * (1.0 - D)

        loss = nn.SmoothL1Loss()(q_curr, q_tg)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % DRL_CONFIG['target_update_freq'] == 0:
            for p, tp in zip(self.policy_net.parameters(),
                             self.target_net.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        self.last_loss = float(loss.item())
        return self.last_loss

    def decay_epsilon(self, *_):
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)

    def update_adaptive_params(self, *_):
        if not self.adaptive or len(self._reward_buf) < ADAPTIVE_CONFIG['window']:
            return
        var = float(np.var(list(self._reward_buf)))
        gs, ls = ADAPTIVE_CONFIG['gamma_step'], ADAPTIVE_CONFIG['lr_step']
        if var > ADAPTIVE_CONFIG['var_high_thresh']:
            self._gamma = max(self._gamma_min, self._gamma - gs)
            self._lr = max(ADAPTIVE_CONFIG['lr_min'], self._lr - ls)
        elif var < ADAPTIVE_CONFIG['var_low_thresh']:
            self._gamma = min(self._gamma_max, self._gamma + gs)
            self._lr = min(ADAPTIVE_CONFIG['lr_max'], self._lr + ls)
        for pg in self.optimizer.param_groups:
            pg['lr'] = self._lr

    @property
    def gamma(self):
        return self._gamma

    def save(self, path):
        torch.save({'policy': self.policy_net.state_dict(),
                    'target': self.target_net.state_dict(),
                    'optim':  self.optimizer.state_dict(),
                    'epsilon': self.epsilon, 'gamma': self._gamma}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(ck['policy'])
        self.target_net.load_state_dict(ck['target'])
        self.optimizer.load_state_dict(ck['optim'])
        self.epsilon = ck.get('epsilon', self.eps_end)
        self._gamma = ck.get('gamma', self._gamma)
