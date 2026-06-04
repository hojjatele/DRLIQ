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
        """هر بار که محیط تغییر کرد فراخوانی شود (برداری‌شده با numpy)."""
        self._ch_ids.clear()
        self._clusters.clear()
        self._member_to_ch.clear()

        n = len(vehicles)
        if n == 0:
            return
        ids   = [v.id for v in vehicles]
        pos   = np.array([v.position for v in vehicles], dtype=np.float64)
        ncnt  = np.array([len(v.neighbors) for v in vehicles])
        # ماتریس فاصله‌ی جفتیِ مربع (یک‌بار، برداری)
        diff  = pos[:, None, :] - pos[None, :, :]
        d2    = np.einsum('ijk,ijk->ij', diff, diff)
        R2    = self.cluster_radius ** 2

        assigned = np.zeros(n, dtype=bool)
        order = np.argsort(-ncnt)   # پرهمسایه‌ترین ابتدا
        for oi in order:
            if assigned[oi]:
                continue
            ch_id = ids[oi]
            self._ch_ids.add(ch_id)
            within = (d2[oi] <= R2) & (~assigned)
            within[oi] = True
            members = []
            for j in np.nonzero(within)[0]:
                assigned[j] = True
                self._member_to_ch[ids[j]] = ch_id
                members.append(ids[j])
            self._clusters[ch_id] = members

    def is_cluster_head(self, vid: int) -> bool:
        return vid in self._ch_ids

    def same_cluster(self, vid1: int, vid2: int) -> bool:
        ch1 = self._member_to_ch.get(vid1)
        ch2 = self._member_to_ch.get(vid2)
        return ch1 is not None and ch1 == ch2

    def get_ch(self, vid: int):
        return self._member_to_ch.get(vid)
