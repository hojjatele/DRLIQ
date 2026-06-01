"""
cluster_manager.py — HEAD-RL v2/v3
خوشه‌بندی پویا بر اساس فاصله؛ پرهمسایه‌ترین گره به عنوان CH
"""
import numpy as np

class ClusterManager:

    def __init__(self, cluster_radius: float = 350.0):
        self.cluster_radius = cluster_radius
        self._ch_ids   = set()
        self._clusters = {}   # ch_id -> [member_id, ...]
        self._member_to_ch = {}

    def update(self, vehicles):
        """هر بار که محیط تغییر کرد فراخوانی شود."""
        self._ch_ids.clear()
        self._clusters.clear()
        self._member_to_ch.clear()

        assigned = set()
        # مرتب از پرهمسایه به کم‌همسایه
        sorted_v = sorted(vehicles, key=lambda v: len(v.neighbors), reverse=True)

        for v in sorted_v:
            if v.id in assigned:
                continue
            # v به عنوان CH
            self._ch_ids.add(v.id)
            members = [v.id]
            assigned.add(v.id)
            for u in vehicles:
                if u.id in assigned:
                    continue
                dx = v.position[0] - u.position[0]
                dy = v.position[1] - u.position[1]
                if (dx*dx + dy*dy) <= self.cluster_radius**2:
                    members.append(u.id)
                    assigned.add(u.id)
                    self._member_to_ch[u.id] = v.id
            self._clusters[v.id] = members
            self._member_to_ch[v.id] = v.id

    def is_cluster_head(self, vid: int) -> bool:
        return vid in self._ch_ids

    def same_cluster(self, vid1: int, vid2: int) -> bool:
        ch1 = self._member_to_ch.get(vid1)
        ch2 = self._member_to_ch.get(vid2)
        return ch1 is not None and ch1 == ch2

    def get_ch(self, vid: int):
        return self._member_to_ch.get(vid)
