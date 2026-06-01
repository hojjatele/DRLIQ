"""
vanet_env.py — HEAD-RL v3
اصلاحات نسبت به v2:
  1. [FIX] Cluster bonus فقط در تحویل موفق (نه هر هاپ) → رفع Reward Hacking
  2. [FIX] Hop penalty: -0.25 در هر هاپ میانی → کاهش هاپ → کاهش delay
  3. [FIX] پاداش progress با محدودکننده hop → تشویق مسیر کوتاه‌تر
  4. [حفظ] dist_to_dst به عنوان بُعد ششم state
  5. [حفظ] EMA smoothing معیارها
  6. [حفظ] ClusterManager
"""
import numpy as np
from config import (SIMULATION_AREA, VEHICLE_CONFIG, DRL_CONFIG,
                    TRAINING_CONFIG, CLUSTER_CONFIG, FUZZY_CONFIG)
from vehicle import Vehicle
from metrics import MetricsCalculator
from cluster_manager import ClusterManager
from fuzzy_module import compute_lqs

_MAX_DIST = np.sqrt(SIMULATION_AREA['width']**2 + SIMULATION_AREA['height']**2)


def _dist(p1, p2) -> float:
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


class VANETEnvironment:

    def __init__(self, num_vehicles: int = None):
        self.num_vehicles    = num_vehicles or VEHICLE_CONFIG['num_vehicles']
        self.max_neighbors   = DRL_CONFIG['max_neighbors']
        self.state_dim       = DRL_CONFIG['state_dim']        # 6
        self.observation_dim = DRL_CONFIG['observation_dim']  # 90
        self.action_dim      = self.max_neighbors

        self.metrics_calc    = MetricsCalculator()
        self.cluster_mgr     = ClusterManager()

        self.vehicles          = []
        self.source            = None
        self.destination       = None
        self.current_node      = None
        self.current_neighbors = []
        self.visited_nodes     = set()
        self.step_count        = 0
        self.max_steps         = TRAINING_CONFIG['max_steps_per_episode']
        self.total_delay       = 0.0
        self.total_hops        = 0
        self._prev_dist_to_dst = 0.0
        self._ch_used_in_path  = False   # ← v3: آیا CH در مسیر استفاده شد؟

    # ── Reset ──────────────────────────────────────────────────────
    def reset(self) -> np.ndarray:
        self.metrics_calc.reset_cache()
        self.vehicles = []
        g  = int(np.ceil(np.sqrt(self.num_vehicles)))
        cw = SIMULATION_AREA['width']  / g
        ch = SIMULATION_AREA['height'] / g
        for i in range(self.num_vehicles):
            row = i // g;  col = i % g
            px  = col * cw + np.random.uniform(0, cw * 0.8)
            py  = row * ch + np.random.uniform(0, ch * 0.8)
            self.vehicles.append(Vehicle(i, position=[px, py]))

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

        self.current_node      = self.source
        self.visited_nodes     = {self.source.id}
        self.step_count        = 0
        self.total_delay       = 0.0
        self.total_hops        = 0
        self._prev_dist_to_dst = _dist(self.source.position, self.destination.position)
        self._ch_used_in_path  = False   # ← v3: ریست

        return self._get_state()

    def _update_all_neighbors(self):
        for v in self.vehicles:
            v.neighbors = [u for u in self.vehicles if v.is_in_range(u)]

    # ─────────────────────────────────────────────────────────────
    # State: بردار 90-بُعدی (15 × 6)
    # هر همسایه: [P, L, R_norm, Pe, LQS, dist_to_dst_norm]
    # ─────────────────────────────────────────────────────────────
    def _get_state(self) -> np.ndarray:
        all_nbrs  = self.current_node.neighbors
        unvisited = [n for n in all_nbrs if n.id not in self.visited_nodes]
        pool      = unvisited if unvisited else all_nbrs

        pool.sort(key=lambda n: _dist(n.position, self.destination.position))
        self.current_neighbors = pool[:self.max_neighbors]

        state = np.zeros(self.observation_dim, dtype=np.float32)
        for i, nbr in enumerate(self.current_neighbors):
            metrics = self.metrics_calc.get_all_metrics_smoothed(
                self.current_node, nbr)   # shape (5,)

            dist_nbr_to_dst = _dist(nbr.position, self.destination.position)
            dist_norm = 1.0 - float(np.clip(dist_nbr_to_dst / _MAX_DIST, 0.0, 1.0))

            feat = np.append(metrics, dist_norm)   # shape (6,)
            state[i * self.state_dim: (i + 1) * self.state_dim] = feat

        return state

    # ── Step ───────────────────────────────────────────────────────
    def step(self, action: int):
        self.step_count += 1

        if len(self.current_neighbors) == 0:
            return self._get_state(), -5.0, True, {
                'success': False, 'reason': 'no_neighbors',
                'hops': 0, 'delay': 0.0}

        action   = min(action, len(self.current_neighbors) - 1)
        next_hop = self.current_neighbors[action]

        # ─── متریک‌های لینک ─────────────────────────────────────
        P      = self.metrics_calc.calculate_interruption_probability(
                     self.current_node, next_hop)
        L      = self.metrics_calc.calculate_network_load(
                     self.current_node, next_hop)
        R      = self.metrics_calc.calculate_transmission_rate(
                     self.current_node, next_hop)
        Pe     = self.metrics_calc.calculate_error_rate(
                     self.current_node, next_hop)
        R_norm = float(np.clip(R / self.metrics_calc._R_max, 0.0, 1.0))
        lqs    = compute_lqs(P, L, R_norm, Pe)

        hop_delay = self.metrics_calc.calculate_delay(self.current_node, next_hop)
        self.total_delay += hop_delay
        self.total_hops  += 1

        if np.random.random() < Pe * 0.5:
            return self._get_state(), -1.0, self.step_count >= self.max_steps, {
                'success': False, 'reason': 'tx_failed',
                'hops': self.total_hops, 'delay': self.total_delay}

        self.visited_nodes.add(next_hop.id)
        self.current_node = next_hop

        # ── ردیابی CH در مسیر ← v3 ──────────────────────────────
        if CLUSTER_CONFIG['enabled'] and self.cluster_mgr.is_cluster_head(next_hop.id):
            self._ch_used_in_path = True

        # ═══════════════════════════════════════════════════════
        # تابع پاداش HEAD-RL v3 — اصلاح‌شده
        # ═══════════════════════════════════════════════════════
        lqs_w    = FUZZY_CONFIG['lqs_weight']          # 0.42
        qos_raw  = 0.30*(1-P) + 0.15*(1-L) + 0.25*R_norm + 0.10*(1-Pe)
        qos      = (1 - lqs_w) * qos_raw + lqs_w * lqs

        old_dist = self._prev_dist_to_dst
        new_dist = _dist(self.current_node.position, self.destination.position)
        progress = (old_dist - new_dist) / max(old_dist, 1.0)
        self._prev_dist_to_dst = new_dist

        # الف) تحویل موفق
        if self.current_node.id == self.destination.id:
            # ← v3: cluster bonus فقط اینجا، نه در هاپ‌های میانی
            ch_bonus = CLUSTER_CONFIG['delivery_ch_bonus'] if self._ch_used_in_path else 0.0
            reward = 20.0 - 0.3 * self.total_hops + qos + lqs + ch_bonus
            return self._get_state(), float(np.clip(reward, -5.0, 30.0)), True, {
                'success': True, 'reason': 'delivered',
                'hops': self.total_hops, 'delay': self.total_delay}

        # ب) نزدیک به مقصد
        if self.destination in self.current_node.neighbors:
            reward = 5.0 + qos + 0.5 * lqs

        else:
            # ج) هاپ میانی
            # ← v3: hop_penalty برای جلوگیری از هاپ اضافی
            hop_penalty = CLUSTER_CONFIG['hop_penalty']   # -0.25
            reward = 2.0 * progress * (1.0 + lqs) + qos + hop_penalty

        # به‌روزرسانی موقعیت و خوشه
        for v in self.vehicles:
            v.update_position(dt=0.05)
        self._update_all_neighbors()
        self.cluster_mgr.update(self.vehicles)

        done = self.step_count >= self.max_steps
        if done and self.current_node.id != self.destination.id:
            reward -= 3.0

        return self._get_state(), float(np.clip(reward, -5.0, 30.0)), done, {
            'success': False,
            'reason':  'timeout' if done else 'ongoing',
            'hops':    self.total_hops,
            'delay':   self.total_delay}
