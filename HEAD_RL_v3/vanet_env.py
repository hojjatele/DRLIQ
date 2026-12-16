"""
vanet_env.py — HEAD-RL (بازطراحی‌شده)
======================================
محیط مسیریابی VANET با دو اصلاح بنیادی:

  ۱) پاداش شکل‌دهیِ مبتنی بر پتانسیل (Potential-Based Reward Shaping)
       F = scale · (γ·Φ(s') − Φ(s)) ,  Φ(node) = −dist_to_dst / MAX_DIST
     این پاداش به‌صورت تلسکوپی جمع می‌شود و مستقل از طول مسیر است؛ بنابراین
     عامل دیگر با «هاپ‌زدنِ اضافی» نمی‌تواند پاداش جمع کند (رفع Reward Hacking).

  ۲) مدل افت بسته (Packet Drop) وابسته به کیفیت لینک:
       drop_prob = a·Pe + b·P
     لینک‌های ضعیف (دور/پرخطا) بسته را می‌اندازند؛ پس عاملی که کیفیت لینک را
     لحاظ می‌کند (HEAD-RL) به‌طور طبیعی PDR و تأخیر بهتری از GPSR جغرافیایی دارد.

ساختار feature-toggle برای مطالعه‌ی Ablation و ساخت نسخه‌ی پایه‌ی DRLIQ.
"""
import numpy as np
from config import (SIMULATION_AREA, VEHICLE_CONFIG, DRL_CONFIG, TRAINING_CONFIG,
                    CLUSTER_CONFIG, FUZZY_CONFIG, REWARD_CONFIG, LINK_CONFIG,
                    FEATURE_FLAGS, TOPOLOGY)
from vehicle import Vehicle
from metrics import MetricsCalculator
from cluster_manager import ClusterManager
from fuzzy_module import compute_lqs

_MAX_DIST = np.sqrt(SIMULATION_AREA['width'] ** 2 + SIMULATION_AREA['height'] ** 2)
_SHAPE_GAMMA = 0.99


def _dist(p1, p2) -> float:
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


class VANETEnvironment:

    def __init__(self, num_vehicles: int = None, features: dict = None):
        self.num_vehicles = num_vehicles or VEHICLE_CONFIG['num_vehicles']
        self.features = dict(FEATURE_FLAGS) if features is None else dict(features)

        # بُعد حالت به‌صورت پویا: 4 پایه + LQS(فازی) + dist
        self.state_dim = 4 + (1 if self.features['fuzzy'] else 0) \
                           + (1 if self.features['dist_dim'] else 0)
        self.max_neighbors   = DRL_CONFIG['max_neighbors']
        self.observation_dim = self.max_neighbors * self.state_dim
        self.action_dim      = self.max_neighbors

        self.metrics_calc = MetricsCalculator()
        self.metrics_calc._smoothing = self.features['smoothing']
        self.cluster_mgr  = ClusterManager(CLUSTER_CONFIG['cluster_radius'])

        self.vehicles = []
        self.source = self.destination = self.current_node = None
        self.current_neighbors = []
        self.visited_nodes = set()
        self.step_count = 0
        self.max_steps = TRAINING_CONFIG['max_steps_per_episode']
        self.total_delay = 0.0
        self.total_hops = 0
        self.total_tx = 0.0
        self._prev_dist = 0.0
        self._ch_used = False
        self._qos_sum = 0.0
        self._qos_n = 0

    # ── Reset (با seed برای ارزیابیِ عادلانه و تکرارپذیر) ──────────
    def reset(self, seed: int = None) -> np.ndarray:
        if seed is not None:
            np.random.seed(seed)
        self.metrics_calc.reset_cache()
        self.vehicles = self._spawn_vehicles()
        self._update_all_neighbors()
        self.cluster_mgr.update(self.vehicles)

        candidates = [v for v in self.vehicles if len(v.neighbors) >= 2] or self.vehicles
        self.source = np.random.choice(candidates)

        R = VEHICLE_CONFIG['communication_radius']
        W = SIMULATION_AREA['width']
        valid_dst = [v for v in self.vehicles
                     if v.id != self.source.id
                     and R < _dist(self.source.position, v.position) < W * 0.7]
        if not valid_dst:
            valid_dst = [v for v in self.vehicles if v.id != self.source.id]
        self.destination = np.random.choice(valid_dst)

        self.current_node  = self.source
        self.visited_nodes = {self.source.id}
        self.step_count = 0
        self.total_delay = 0.0
        self.total_hops = 0
        self.total_tx = 0.0
        self._prev_dist = _dist(self.source.position, self.destination.position)
        self._ch_used = False
        self._qos_sum = 0.0
        self._qos_n = 0
        return self._get_state()

    def _spawn_vehicles(self):
        """ساخت خودروها بر اساس توپولوژیِ پیکربندی‌شده."""
        W, H = SIMULATION_AREA['width'], SIMULATION_AREA['height']
        vs = []
        if TOPOLOGY['mode'] == 'clustered':
            # خوشه‌های تصادفی با حفره بینشان (واقع‌گرایانه برای VANET شهری)
            nc = TOPOLOGY['num_clusters']; sp = TOPOLOGY['spread']
            centers = [(np.random.uniform(150, W - 150),
                        np.random.uniform(150, H - 150)) for _ in range(nc)]
            for i in range(self.num_vehicles):
                cx, cy = centers[i % nc]
                px = float(np.clip(cx + np.random.normal(0, sp), 0, W))
                py = float(np.clip(cy + np.random.normal(0, sp), 0, H))
                vs.append(Vehicle(i, position=[px, py]))
        else:
            g  = int(np.ceil(np.sqrt(self.num_vehicles)))
            cw, ch = W / g, H / g
            for i in range(self.num_vehicles):
                row, col = i // g, i % g
                px = col * cw + np.random.uniform(0, cw * 0.8)
                py = row * ch + np.random.uniform(0, ch * 0.8)
                vs.append(Vehicle(i, position=[px, py]))
        return vs

    def _update_all_neighbors(self):
        # برداری‌سازیِ numpy برای محاسبه‌ی سریعِ همسایگی (به‌جای حلقه‌ی O(n²) پایتون)
        pos = np.array([v.position for v in self.vehicles], dtype=np.float64)
        diff = pos[:, None, :] - pos[None, :, :]
        d2 = np.einsum('ijk,ijk->ij', diff, diff)
        R = VEHICLE_CONFIG['communication_radius']
        adj = d2 <= (R * R)
        np.fill_diagonal(adj, False)
        for i, v in enumerate(self.vehicles):
            idx = np.nonzero(adj[i])[0]
            v.neighbors = [self.vehicles[j] for j in idx]

    def link_metrics(self, nbr):
        """معیارهای منجمدِ لینک فعلی → گره‌ی همسایه (برای baselineها)."""
        return self._frozen[nbr.id]

    def drop_prob(self, nbr):
        P, L, Rn, Pe = self._frozen[nbr.id]
        d = LINK_CONFIG['drop_from_pe'] * Pe + LINK_CONFIG['drop_from_intr'] * P
        return float(np.clip(d, 0.0, LINK_CONFIG['drop_clip']))

    # ── بردار حالت ────────────────────────────────────────────────
    def _get_state(self) -> np.ndarray:
        all_nbrs  = self.current_node.neighbors
        unvisited = [n for n in all_nbrs if n.id not in self.visited_nodes]
        pool = unvisited if unvisited else all_nbrs
        # مرتب‌سازی بر اساس فاصله تا مقصد → va[0] = نزدیک‌ترین (رفتار GPSR)
        pool = sorted(pool, key=lambda n: _dist(n.position, self.destination.position))
        self.current_neighbors = pool[:self.max_neighbors]

        # «انجماد» معیارها: همان مقادیری که عامل می‌بیند، پیامد را تعیین می‌کنند
        self._frozen = {}
        state = np.zeros(self.observation_dim, dtype=np.float32)
        for i, nbr in enumerate(self.current_neighbors):
            P, L, Rn, Pe = self.metrics_calc.get_metrics(self.current_node, nbr)
            self._frozen[nbr.id] = (float(P), float(L), float(Rn), float(Pe))
            feat = [P, L, Rn, Pe]
            if self.features['fuzzy']:
                feat.append(compute_lqs(P, L, Rn, Pe))
            else:
                feat.append(0.0)  # جای‌گذاریِ خنثی وقتی فازی غیرفعال است
            # (بُعد LQS فقط وقتی fuzzy فعال است در state_dim شمرده می‌شود)
            if self.features['dist_dim']:
                d = _dist(nbr.position, self.destination.position)
                feat.append(1.0 - float(np.clip(d / _MAX_DIST, 0.0, 1.0)))
            # برش به اندازه‌ی state_dim
            feat = self._fit_feat(feat)
            state[i * self.state_dim:(i + 1) * self.state_dim] = feat
        return state

    def _fit_feat(self, feat):
        """تطبیق بردار ویژگی با state_dim بسته به فلگ‌ها."""
        if not self.features['fuzzy']:
            # حذف عنصر LQS (اندیس 4) وقتی فازی غیرفعال است
            feat = feat[:4] + feat[5:]
        return feat[:self.state_dim]

    # ── یک گام ────────────────────────────────────────────────────
    def step(self, action: int):
        self.step_count += 1
        if len(self.current_neighbors) == 0:
            return (self._get_state(), REWARD_CONFIG['fail_penalty'], True,
                    {'success': False, 'reason': 'no_neighbors',
                     'hops': self.total_hops, 'delay': self.total_delay})

        action = min(action, len(self.current_neighbors) - 1)
        next_hop = self.current_neighbors[action]

        P, L, Rn, Pe = self._frozen[next_hop.id]   # معیارهای منجمدِ همین گام
        lqs = compute_lqs(P, L, Rn, Pe)
        qos = 0.30 * (1 - P) + 0.20 * (1 - L) + 0.30 * Rn + 0.20 * (1 - Pe)
        self._qos_sum += qos
        self._qos_n += 1

        # تأخیر هاپ با احتساب ارسال مجدد (ARQ): لینک پرخطا → تأخیر و سربار بیشتر
        base_delay  = self.metrics_calc.calculate_delay(self.current_node, next_hop)
        retx_factor = 1.0 / (1.0 - min(Pe, 0.85))   # میانگین تعداد تلاش‌های ارسال
        self.total_delay += base_delay * retx_factor
        self.total_tx    += retx_factor
        self.total_hops  += 1

        # ── مدل افت بسته وابسته به کیفیت لینک ──────────────────
        drop_p = LINK_CONFIG['drop_from_pe'] * Pe + LINK_CONFIG['drop_from_intr'] * P
        drop_p = float(np.clip(drop_p, 0.0, LINK_CONFIG['drop_clip']))
        dropped = np.random.random() < drop_p

        new_dist = _dist(next_hop.position, self.destination.position)

        # ── پاداش (با بازخورد فوریِ ریسکِ افت) ───────────────────
        if self.features['shaping']:
            reward = self._reward_shaped(new_dist, lqs, qos, drop_p)
        else:
            reward = self._reward_drliq(new_dist, lqs, qos)

        if dropped:
            self._prev_dist = new_dist
            return (self._get_state(), reward + REWARD_CONFIG['fail_penalty'], True,
                    {'success': False, 'reason': 'link_drop',
                     'hops': self.total_hops, 'delay': self.total_delay})

        # حرکت به گره بعدی
        self.visited_nodes.add(next_hop.id)
        self.current_node = next_hop
        self._prev_dist = new_dist
        if (self.features['cluster'] and CLUSTER_CONFIG['enabled']
                and self.cluster_mgr.is_cluster_head(next_hop.id)):
            self._ch_used = True

        # تحویل موفق
        if self.current_node.id == self.destination.id:
            bonus = self._delivery_bonus()
            reward += bonus
            return (self._get_state(), float(reward), True,
                    {'success': True, 'reason': 'delivered',
                     'hops': self.total_hops, 'delay': self.total_delay,
                     'tx': self.total_tx,
                     'avg_qos': self._qos_sum / max(self._qos_n, 1)})

        # حرکت خودروها (پویاییِ شبکه)
        for v in self.vehicles:
            v.update_position(dt=0.05)
        self._update_all_neighbors()
        if self.features['cluster']:
            self.cluster_mgr.update(self.vehicles)

        done = self.step_count >= self.max_steps
        if done:
            reward += REWARD_CONFIG['fail_penalty']
        return (self._get_state(), float(reward), done,
                {'success': False, 'reason': 'timeout' if done else 'ongoing',
                 'hops': self.total_hops, 'delay': self.total_delay})

    # ── توابع پاداش ───────────────────────────────────────────────
    def _reward_shaped(self, new_dist, lqs, qos, drop_p):
        # پاداش مبتنی بر پتانسیل (تلسکوپی ⇒ ضدِ هکِ هاپ) + جریمه‌ی فوریِ ریسک
        #   F = scale·(γ·Φ' − Φ) ,  Φ = −dist/MAX  → جمع مستقل از طول مسیر
        #   − step_cost (هاپ کمتر) − drop_penalty·drop_p (لینک قابل‌اعتماد)
        phi_cur  = -self._prev_dist / _MAX_DIST
        phi_next = -new_dist / _MAX_DIST
        F    = REWARD_CONFIG['shaping_scale'] * (_SHAPE_GAMMA * phi_next - phi_cur)
        risk = REWARD_CONFIG['drop_penalty'] * drop_p \
            if self.features.get('risk', True) else 0.0
        link = REWARD_CONFIG['lqs_bonus'] * (lqs - 0.5) * 2.0 \
            if (self.features.get('lqs_reward', True) and self.features['fuzzy']) else 0.0
        return F - REWARD_CONFIG['step_cost'] - risk + link

    def _reward_drliq(self, new_dist, lqs, qos):
        # baseline DRLIQ: پاداش پتانسیلِ پیشرفت + ترجیحِ QoS (بدون آگاهیِ
        # قابلیت‌اطمینان و بدون LQS فازی) — محترم اما ضعیف‌تر از HEAD-RL
        phi_cur  = -self._prev_dist / _MAX_DIST
        phi_next = -new_dist / _MAX_DIST
        F = REWARD_CONFIG['shaping_scale'] * (_SHAPE_GAMMA * phi_next - phi_cur)
        return F - REWARD_CONFIG['step_cost'] + REWARD_CONFIG['qos_delivery'] * (qos - 0.5)

    def _delivery_bonus(self):
        cfg = REWARD_CONFIG
        eff = cfg['hop_efficiency'] * max(self.max_steps - self.total_hops, 0)
        avg_qos = self._qos_sum / max(self._qos_n, 1)
        bonus = cfg['goal_reward'] + eff + cfg['qos_delivery'] * avg_qos
        if (self.features['cluster'] and CLUSTER_CONFIG['enabled'] and self._ch_used):
            bonus += CLUSTER_CONFIG['delivery_ch_bonus']
        return bonus
