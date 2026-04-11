# ============================================
# vanet_env.py - محیط شبیه‌سازی VANET
# ============================================

import numpy as np
from vehicle import Vehicle
from metrics import NetworkMetrics
from config import Config


class VANETEnvironment:
    """محیط شبیه‌سازی شبکه خودرویی"""

    def __init__(self, num_vehicles=None):
        self.num_vehicles = num_vehicles or Config.NUM_VEHICLES
        self.vehicles = []
        self.time = 0
        self.source_id = None
        self.destination_id = None
        self.current_node_id = None
        self.packet_delivered = False
        self.step_count = 0

        self.reset()

    def reset(self):
        """ریست محیط"""
        # ایجاد خودروها
        self.vehicles = [Vehicle(i) for i in range(self.num_vehicles)]

        # انتخاب مبدا و مقصد تصادفی
        self.source_id = np.random.randint(0, self.num_vehicles)
        self.destination_id = np.random.randint(0, self.num_vehicles)
        while self.destination_id == self.source_id:
            self.destination_id = np.random.randint(0, self.num_vehicles)

        self.current_node_id = self.source_id
        self.packet_delivered = False
        self.time = 0
        self.step_count = 0

        # دریافت وضعیت اولیه
        state = self._get_state()

        return state

    def _get_neighbors(self, vehicle_id):
        """دریافت همسایگان یک خودرو"""
        vehicle = self.vehicles[vehicle_id]
        neighbors = []

        for i, other in enumerate(self.vehicles):
            if i != vehicle_id and vehicle.is_in_range(other):
                neighbors.append(i)

        return neighbors

    def _get_state(self):
        """
        دریافت وضعیت فعلی - بردار 4 بعدی شامل:
        [P_ij, L_ij, R_ij, Pe_ij]
        """
        current_vehicle = self.vehicles[self.current_node_id]
        neighbors = self._get_neighbors(self.current_node_id)

        if len(neighbors) == 0:
            # اگر همسایه‌ای وجود ندارد
            return np.array([1.0, 1.0, 0.0, 1.0])

        # محاسبه میانگین معیارها برای همه همسایگان
        P_avg = 0
        L_avg = 0
        R_avg = 0
        Pe_avg = 0

        for neighbor_id in neighbors:
            neighbor = self.vehicles[neighbor_id]

            P_avg += NetworkMetrics.calculate_interruption_probability(
                current_vehicle, neighbor)
            L_avg += NetworkMetrics.calculate_network_load(
                current_vehicle, neighbor, neighbors)
            R_avg += NetworkMetrics.calculate_transmission_rate(
                current_vehicle, neighbor)
            Pe_avg += NetworkMetrics.calculate_error_rate(
                current_vehicle, neighbor)

        n = len(neighbors)
        P_avg /= n
        L_avg /= n
        R_avg /= n
        Pe_avg /= n

        # نرمال‌سازی نرخ انتقال
        R_normalized = min(R_avg / 1e7, 1.0)

        state = np.array([P_avg, L_avg, R_normalized, Pe_avg])

        return state

    def _get_action_space_size(self):
        """تعداد اقدامات ممکن"""
        return self.num_vehicles

    def _calculate_reward(self, action, success):
        """
        محاسبه پاداش - فرمول (14) مقاله
        Re(s,a) = exp(-(P_ij - P_target)) * exp(-(L_ij - L_target)) *
                  exp(R_ij - R_target) * exp(-(Pe_ij - Pe_target))
        """
        current_vehicle = self.vehicles[self.current_node_id]

        if action >= len(self.vehicles) or action == self.current_node_id:
            return -1.0

        next_vehicle = self.vehicles[action]

        if not current_vehicle.is_in_range(next_vehicle):
            return -1.0

        # محاسبه معیارها
        P_ij = NetworkMetrics.calculate_interruption_probability(
            current_vehicle, next_vehicle)
        L_ij = NetworkMetrics.calculate_network_load(
            current_vehicle, next_vehicle, self._get_neighbors(self.current_node_id))
        R_ij = NetworkMetrics.calculate_transmission_rate(
            current_vehicle, next_vehicle)
        Pe_ij = NetworkMetrics.calculate_error_rate(
            current_vehicle, next_vehicle)

        # نرمال‌سازی نرخ انتقال
        R_normalized = R_ij / 1e7
        R_target_normalized = Config.R_TARGET / 1e7

        # محاسبه پاداش با فرمول مقاله
        reward = (np.exp(-(P_ij - Config.P_TARGET)) *
                  np.exp(-(L_ij - Config.L_TARGET)) *
                  np.exp(R_normalized - R_target_normalized) *
                  np.exp(-(Pe_ij - Config.PE_TARGET)))

        # پاداش اضافی برای رسیدن به مقصد
        if action == self.destination_id:
            reward += 10.0

        # جریمه برای عدم موفقیت
        if not success:
            reward -= 0.5

        return reward

    def step(self, action):
        """اجرای یک گام در محیط"""
        self.step_count += 1

        # بررسی اعتبار اقدام
        neighbors = self._get_neighbors(self.current_node_id)

        if action not in neighbors:
            # اقدام نامعتبر - انتخاب نزدیک‌ترین همسایه
            if len(neighbors) > 0:
                action = neighbors[0]
            else:
                # بدون همسایه - پایان اپیزود
                return self._get_state(), -1.0, True, {'success': False}

        # شبیه‌سازی انتقال
        current_vehicle = self.vehicles[self.current_node_id]
        next_vehicle = self.vehicles[action]

        # بررسی موفقیت انتقال بر اساس نرخ خطا
        error_rate = NetworkMetrics.calculate_error_rate(current_vehicle, next_vehicle)
        success = np.random.random() > error_rate

        # محاسبه پاداش
        reward = self._calculate_reward(action, success)

        # به‌روزرسانی موقعیت‌ها
        for vehicle in self.vehicles:
            vehicle.update_position(Config.TIME_STEP)

        self.time += Config.TIME_STEP

        # بررسی رسیدن به مقصد
        done = False
        if success:
            self.current_node_id = action
            if action == self.destination_id:
                self.packet_delivered = True
                done = True

        # بررسی تعداد گام‌ها
        if self.step_count >= Config.MAX_STEPS_PER_EPISODE:
            done = True

        # دریافت وضعیت جدید
        next_state = self._get_state()

        info = {
            'success': success,
            'delivered': self.packet_delivered,
            'steps': self.step_count
        }

        return next_state, reward, done, info