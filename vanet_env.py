"""
vanet_env.py - محیط VANET برای الگوریتم DRLIQ
اصلاحات اعمال‌شده:
  1. state = per-link 60-dim (15 همسایه × 4 متریک)  ← بدون progress leakage
  2. تابع پاداش خطی پایدار (بدون exp overflow)
  3. grid-based initialization برای اتصال بهتر
  4. کلاس Vehicle مجزا در vehicle.py
"""
import numpy as np
from config import SIMULATION_AREA, VEHICLE_CONFIG, DRL_CONFIG, QOS_TARGETS, TRAINING_CONFIG
from vehicle import Vehicle
from metrics import MetricsCalculator
from fuzzy_module import compute_lqs


def _dist(p1, p2) -> float:
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


class VANETEnvironment:

    def __init__(self, num_vehicles: int = None):
        self.num_vehicles     = num_vehicles or VEHICLE_CONFIG['num_vehicles']
        self.max_neighbors    = DRL_CONFIG['max_neighbors']        # 15
        self.state_dim        = DRL_CONFIG['state_dim']            # 4
        self.observation_dim  = self.max_neighbors * self.state_dim  # 60
        self.action_dim       = self.max_neighbors
        self.metrics_calc     = MetricsCalculator()

        self.vehicles         = []
        self.source           = None
        self.destination      = None
        self.current_node     = None
        self.current_neighbors= []
        self.visited_nodes    = set()
        self.step_count       = 0
        self.max_steps        = TRAINING_CONFIG['max_steps_per_episode']
        self.total_delay      = 0.0
        self.total_hops       = 0
        self._prev_dist_to_dst = 0.0

    # ==================================================================
    def reset(self) -> np.ndarray:
        # --- grid-based initialization با اغتشاش تصادفی ---
        self.vehicles = []
        g = int(np.ceil(np.sqrt(self.num_vehicles)))
        cw = SIMULATION_AREA['width']  / g
        ch = SIMULATION_AREA['height'] / g
        for i in range(self.num_vehicles):
            row = i // g
            col = i % g
            px  = col * cw + np.random.uniform(0, cw * 0.8)
            py  = row * ch + np.random.uniform(0, ch * 0.8)
            self.vehicles.append(Vehicle(i, position=[px, py]))

        self._update_all_neighbors()

        # انتخاب source با حداقل ۲ همسایه
        candidates = [v for v in self.vehicles if len(v.neighbors) >= 2] or self.vehicles
        self.source = np.random.choice(candidates)

        # انتخاب destination نه خیلی نزدیک نه خیلی دور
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
        self.step_count    = 0
        self.total_delay   = 0.0
        self.total_hops    = 0
        self._prev_dist_to_dst = _dist(self.source.position, self.destination.position)

        return self._get_state()

    # ==================================================================
    def _update_all_neighbors(self):
        for v in self.vehicles:
            v.neighbors = [u for u in self.vehicles if v.is_in_range(u)]

    # ==================================================================
    def _get_state(self) -> np.ndarray:
        """
        بردار 60-dim:  برای هر همسایه  [P, L, R_norm, Pe]
        همسایگان بر اساس فاصله تا مقصد مرتب می‌شوند.
        ⚠️  هیچ اطلاعات progress/geographicاي داخل state نیست.
        """
        all_nbrs  = self.current_node.neighbors
        unvisited = [n for n in all_nbrs if n.id not in self.visited_nodes]
        pool      = unvisited if unvisited else all_nbrs

        # مرتب‌سازی بر اساس فاصله تا مقصد (برای GPSR-like behavior در baseline‌ها)
        pool.sort(key=lambda n: _dist(n.position, self.destination.position))
        self.current_neighbors = pool[:self.max_neighbors]

        state = np.zeros(self.observation_dim, dtype=np.float32)
        for i, nbr in enumerate(self.current_neighbors):
            metrics = self.metrics_calc.get_all_metrics(self.current_node, nbr)
            state[i * self.state_dim: (i + 1) * self.state_dim] = metrics
        return state

    # ==================================================================
    def step(self, action: int):
        self.step_count += 1
        info = {'success': False, 'reason': 'ongoing', 'hops': 0, 'delay': 0.0}

        if len(self.current_neighbors) == 0:
            return self._get_state(), -5.0, True,                    {'success': False, 'reason': 'no_neighbors', 'hops': 0, 'delay': 0.0}

        action = min(action, len(self.current_neighbors) - 1)
        next_hop = self.current_neighbors[action]

        # محاسبه متریک‌های لینک انتخاب‌شده
        P = self.metrics_calc.calculate_interruption_probability(self.current_node, next_hop)
        L = self.metrics_calc.calculate_network_load(self.current_node, next_hop)
        R = self.metrics_calc.calculate_transmission_rate(self.current_node, next_hop)
        Pe = self.metrics_calc.calculate_error_rate(self.current_node, next_hop)
        R_norm = float(np.clip(R / self.metrics_calc._R_max, 0.0, 1.0))
        lqs = compute_lqs(P, L, R_norm, Pe)

        hop_delay = self.metrics_calc.calculate_delay(self.current_node, next_hop)
        self.total_delay += hop_delay
        self.total_hops  += 1

        # شبیه‌سازی موفقیت ارسال
        tx_success = np.random.random() > (Pe * 0.5)
        if not tx_success:
            reward = -1.0
            done   = self.step_count >= self.max_steps
            return self._get_state(), reward, done,                    {'success': False, 'reason': 'tx_failed',
                    'hops': self.total_hops, 'delay': self.total_delay}

        # انتقال گره فعلی
        self.visited_nodes.add(next_hop.id)
        self.current_node = next_hop

        # ===================== تابع پاداش خطی (فرمول اصلاح‌شده) =====================
        # پاداش QoS: وزن‌دار خطی − بدون exp overflow
        w1, w2, w3, w4 = 0.35, 0.20, 0.30, 0.15
        qos = w1*(1.0-P) + w2*(1.0-L) + w3*R_norm + w4*(1.0-Pe)

        # پیشرفت جغرافیایی
        old_dist = self._prev_dist_to_dst
        new_dist = _dist(self.current_node.position, self.destination.position)
        progress = (old_dist - new_dist) / max(old_dist, 1.0)
        self._prev_dist_to_dst = new_dist

        if self.current_node.id == self.destination.id:
            # پاداش تحویل + کاهش بر اساس تعداد هاپ
            reward = 20.0 - 0.3 * self.total_hops + qos
            info   = {'success': True, 'reason': 'delivered',
                      'hops': self.total_hops, 'delay': self.total_delay}
            return self._get_state(), float(np.clip(reward, -5.0, 25.0)), True, info

        if self.destination in self.current_node.neighbors:
            reward = 5.0 + qos
        else:
            reward = 2.0 * progress * (1.0 + lqs) + qos - 0.2   # جریمه گام
        # ============================================================================

        # به‌روزرسانی موقعیت‌ها
        for v in self.vehicles:
            v.update_position(dt=0.05)
        self._update_all_neighbors()

        done = self.step_count >= self.max_steps
        if done and self.current_node.id != self.destination.id:
            reward -= 3.0   # جریمه timeout

        info = {'success': False, 'reason': 'timeout' if done else 'ongoing',
                'hops': self.total_hops, 'delay': self.total_delay}
        return self._get_state(), float(np.clip(reward, -5.0, 25.0)), done, info
