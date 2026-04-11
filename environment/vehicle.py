import numpy as np
from config import Config


class Vehicle:
    def __init__(self, vehicle_id, position=None, velocity=None):
        self.id = vehicle_id

        # موقعیت اولیه تصادفی
        if position is None:
            self.position = np.array([
                np.random.uniform(0, Config.SIMULATION_AREA[0]),
                np.random.uniform(0, Config.SIMULATION_AREA[1])
            ])
        else:
            self.position = np.array(position)

        # سرعت و جهت اولیه تصادفی
        if velocity is None:
            speed = np.random.uniform(*Config.VEHICLE_SPEED_RANGE)
            angle = np.random.uniform(0, 2 * np.pi)
            self.velocity = np.array([
                speed * np.cos(angle),
                speed * np.sin(angle)
            ])
        else:
            self.velocity = np.array(velocity)

        # صف داده‌ها
        self.data_queue = []
        self.queue_capacity = 100

        # آمار ارتباطی
        self.packets_sent = 0
        self.packets_received = 0
        self.packets_dropped = 0

    def update_position(self, dt):
        """به‌روزرسانی موقعیت خودرو"""
        self.position += self.velocity * dt

        # برخورد با مرزها - بازگشت از طرف دیگر
        for i in range(2):
            if self.position[i] < 0:
                self.position[i] = Config.SIMULATION_AREA[i]
            elif self.position[i] > Config.SIMULATION_AREA[i]:
                self.position[i] = 0

        # تغییر تصادفی جهت حرکت
        if np.random.random() < 0.1:
            angle_change = np.random.uniform(-np.pi / 6, np.pi / 6)
            speed = np.linalg.norm(self.velocity)
            current_angle = np.arctan2(self.velocity[1], self.velocity[0])
            new_angle = current_angle + angle_change
            self.velocity = np.array([
                speed * np.cos(new_angle),
                speed * np.sin(new_angle)
            ])

    def get_distance_to(self, other_vehicle):
        """محاسبه فاصله تا خودروی دیگر"""
        return np.linalg.norm(self.position - other_vehicle.position)

    def get_relative_velocity(self, other_vehicle):
        """محاسبه سرعت نسبی"""
        return np.linalg.norm(self.velocity - other_vehicle.velocity)

    def is_in_range(self, other_vehicle):
        """بررسی اینکه آیا خودروی دیگر در محدوده ارتباطی است"""
        return self.get_distance_to(other_vehicle) <= Config.COMMUNICATION_RADIUS

    def add_to_queue(self, packet):
        """اضافه کردن بسته به صف"""
        if len(self.data_queue) < self.queue_capacity:
            self.data_queue.append(packet)
            return True
        else:
            self.packets_dropped += 1
            return False

    def get_queue_load(self):
        """محاسبه بار صف"""
        return len(self.data_queue) / self.queue_capacity