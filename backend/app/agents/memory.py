from __future__ import annotations

import math

import numpy as np

FOOD_SLOTS = 4
DANGER_SLOTS = 2
REL_SLOTS = 8
HISTORY_SLOTS = 8
NEUTRAL_TRUST = 0.5


class AgentMemory:
    """Bounded numeric SoA memory buffers per agent slot."""

    def __init__(self, capacity: int, dimensions: int, food_decay: float = 0.004) -> None:
        self.capacity = capacity
        self.dimensions = dimensions
        self.food_decay = food_decay

        # Food memory: (pos..., est_quantity, last_seen_tick)
        self.food = np.zeros((capacity, FOOD_SLOTS, dimensions + 2), dtype=np.float64)
        self.food[:, :, -1] = -1.0

        # Danger memory: (pos..., severity, last_seen_tick)
        self.danger = np.zeros((capacity, DANGER_SLOTS, dimensions + 2), dtype=np.float64)
        self.danger[:, :, -1] = -1.0

        # Relationship memory: (other_id, trust, interaction_count, last_tick)
        self.relationships = np.zeros((capacity, REL_SLOTS, 4), dtype=np.float64)
        self.relationships[:, :, 0] = -1.0
        self.relationships[:, :, 1] = NEUTRAL_TRUST
        self.relationships[:, :, 3] = -1.0
        self._trust_cache: list[dict[int, float]] = [{} for _ in range(capacity)]

        # Action history ring buffer: (action, reward)
        self.action_history = np.zeros((capacity, HISTORY_SLOTS, 2), dtype=np.float64)
        self.history_ptr = np.zeros(capacity, dtype=np.int32)

    def reset_slot(self, slot: int) -> None:
        self.food[slot].fill(0.0)
        self.food[slot, :, -1] = -1.0
        self.danger[slot].fill(0.0)
        self.danger[slot, :, -1] = -1.0
        self.relationships[slot].fill(0.0)
        self.relationships[slot, :, 0] = -1.0
        self.relationships[slot, :, 1] = NEUTRAL_TRUST
        self.relationships[slot, :, 3] = -1.0
        self._trust_cache[slot].clear()
        self.action_history[slot].fill(0.0)
        self.history_ptr[slot] = 0

    def record_food(
        self,
        slot: int,
        position: np.ndarray,
        est_quantity: float,
        tick: int,
        match_radius: float = 20.0,
    ) -> None:
        d = self.dimensions
        entries = self.food[slot]
        px = float(position[0])
        py = float(position[1])
        pz = float(position[2]) if d == 3 else 0.0

        # Update matching nearby memory slot if one exists.
        best_match = -1
        best_dist_sq = match_radius * match_radius
        for i in range(FOOD_SLOTS):
            if entries[i, d + 1] < 0.0:
                continue
            dx = float(entries[i, 0]) - px
            dy = float(entries[i, 1]) - py
            dz = (float(entries[i, 2]) - pz) if d == 3 else 0.0
            d_sq = dx * dx + dy * dy + dz * dz
            if d_sq <= best_dist_sq:
                best_dist_sq = d_sq
                best_match = i

        if best_match >= 0:
            entries[best_match, :d] = position
            entries[best_match, d] = est_quantity
            entries[best_match, d + 1] = float(tick)
            return

        # Fill first empty slot or replace the lowest effective-value slot.
        target_idx = -1
        lowest_score = float("inf")
        for i in range(FOOD_SLOTS):
            seen_tick = float(entries[i, d + 1])
            if seen_tick < 0.0:
                target_idx = i
                break
            age = max(0.0, float(tick) - seen_tick)
            score = float(entries[i, d]) * math.exp(-self.food_decay * age)
            if score < lowest_score:
                lowest_score = score
                target_idx = i

        entries[target_idx, :d] = position
        entries[target_idx, d] = est_quantity
        entries[target_idx, d + 1] = float(tick)

    def record_food_batch(
        self,
        slots: np.ndarray,
        positions: np.ndarray,
        est_quantities: np.ndarray,
        tick: int,
        match_radius: float = 20.0,
    ) -> None:
        """Vectorized batch equivalent of `record_food` for unique agent slots."""
        if slots.size == 0:
            return
        d = self.dimensions
        m = self.food[slots]  # (K, FOOD_SLOTS, D+2)
        occupied = m[:, :, d + 1] >= 0.0
        diffs = m[:, :, :d] - positions[:, None, :]
        dist_sq = np.einsum("ksd,ksd->ks", diffs, diffs)
        r_sq = match_radius * match_radius
        matched_mask = occupied & (dist_sq <= r_sq)
        has_match = np.any(matched_mask, axis=1)

        match_d2 = np.where(matched_mask, dist_sq, np.inf)
        best_match = np.argmin(match_d2, axis=1)

        ages = np.maximum(0.0, float(tick) - m[:, :, d + 1])
        scores = np.where(occupied, m[:, :, d] * np.exp(-self.food_decay * ages), -1.0)
        fallback_idx = np.argmin(scores, axis=1)

        target_idx = np.where(has_match, best_match, fallback_idx)
        rows = np.arange(slots.size)
        m[rows, target_idx, :d] = positions
        m[rows, target_idx, d] = est_quantities
        m[rows, target_idx, d + 1] = float(tick)
        self.food[slots] = m

    def clear_food_near(self, slot: int, position: np.ndarray, radius: float) -> None:
        d = self.dimensions
        entries = self.food[slot]
        r_sq = radius * radius
        px = float(position[0])
        py = float(position[1])
        pz = float(position[2]) if d == 3 else 0.0
        for i in range(FOOD_SLOTS):
            if entries[i, d + 1] < 0.0:
                continue
            dx = float(entries[i, 0]) - px
            dy = float(entries[i, 1]) - py
            dz = (float(entries[i, 2]) - pz) if d == 3 else 0.0
            if (dx * dx + dy * dy + dz * dz) <= r_sq:
                entries[i].fill(0.0)
                entries[i, d + 1] = -1.0

    def decay_food(self, alive_mask: np.ndarray) -> None:
        if not np.any(alive_mask):
            return
        d = self.dimensions
        valid = self.food[alive_mask, :, d + 1] >= 0.0
        est = self.food[alive_mask, :, d]
        est[valid] *= 1.0 - self.food_decay
        self.food[alive_mask, :, d] = est

    def best_food(
        self, slot: int, tick: int
    ) -> tuple[np.ndarray, float, float] | None:
        """Return `(position, est_quantity, freshness)` of best remembered food, or None."""
        d = self.dimensions
        entries = self.food[slot]
        best_idx = -1
        best_score = 0.0
        best_freshness = 0.0

        for i in range(FOOD_SLOTS):
            seen_tick = entries[i, d + 1]
            if seen_tick < 0.0 or entries[i, d] <= 1e-6:
                continue
            age = max(0.0, float(tick) - seen_tick)
            freshness = float(np.exp(-self.food_decay * age))
            score = float(entries[i, d]) * freshness
            if score > best_score:
                best_score = score
                best_idx = i
                best_freshness = freshness

        if best_idx < 0:
            return None
        return (
            entries[best_idx, :d].copy(),
            float(entries[best_idx, d]),
            best_freshness,
        )

    def best_food_batch(
        self, slots: np.ndarray, tick: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized lookup returning `(has_mem, positions, est_qty, freshness)` for `slots`."""
        n = slots.size
        d = self.dimensions
        if n == 0:
            return (
                np.empty(0, dtype=bool),
                np.empty((0, d), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        sub = self.food[slots]  # (A, FOOD_SLOTS, d+2)
        seen = sub[:, :, d + 1]
        qty = sub[:, :, d]
        valid = (seen >= 0.0) & (qty > 1e-6)
        ages = np.maximum(0.0, float(tick) - seen)
        freshness = np.where(valid, np.exp(-self.food_decay * ages), 0.0)
        scores = np.where(valid, qty * freshness, -1.0)
        best_slot = np.argmax(scores, axis=1)
        rows = np.arange(n)
        best_scores = scores[rows, best_slot]
        has_mem = best_scores > 0.0
        best_pos = sub[rows, best_slot, :d]
        best_qty = qty[rows, best_slot]
        best_fresh = freshness[rows, best_slot]
        return has_mem, best_pos, best_qty, best_fresh

    def rebuild_trust_cache(self) -> None:
        """Rebuild fast trust lookup dictionaries from `relationships` array."""
        rels = self.relationships
        caches = self._trust_cache
        for s in range(self.capacity):
            d: dict[int, float] = {}
            entries = rels[s]
            for i in range(REL_SLOTS):
                oid = int(entries[i, 0])
                if oid >= 0:
                    d[oid] = float(entries[i, 1])
            caches[s] = d

    def get_trust(self, slot: int, other_id: int) -> float:
        return self._trust_cache[slot].get(other_id, NEUTRAL_TRUST)

    def update_trust(
        self, slot: int, other_id: int, delta: float, tick: int
    ) -> float:
        entries = self.relationships[slot]
        target = -1
        oldest_tick = float("inf")
        for i in range(REL_SLOTS):
            oid = int(entries[i, 0])
            if oid == other_id:
                target = i
                break
            if oid < 0:
                target = i
                break
            if entries[i, 3] < oldest_tick:
                oldest_tick = entries[i, 3]
                target = i

        prev_oid = int(entries[target, 0])
        if prev_oid != other_id:
            if prev_oid >= 0:
                self._trust_cache[slot].pop(prev_oid, None)
            entries[target, 0] = float(other_id)
            entries[target, 1] = NEUTRAL_TRUST
            entries[target, 2] = 0.0

        val = float(entries[target, 1]) + delta
        if val < 0.0:
            val = 0.0
        elif val > 1.0:
            val = 1.0
        entries[target, 1] = val
        entries[target, 2] += 1.0
        entries[target, 3] = float(tick)
        self._trust_cache[slot][other_id] = val
        return val

    def record_action(self, slot: int, action: int, reward: float) -> None:
        ptr = int(self.history_ptr[slot]) % HISTORY_SLOTS
        self.action_history[slot, ptr, 0] = float(action)
        self.action_history[slot, ptr, 1] = float(reward)
        self.history_ptr[slot] = (ptr + 1) % HISTORY_SLOTS

    def record_action_batch(
        self, slots: np.ndarray, actions: np.ndarray, rewards: np.ndarray
    ) -> None:
        if slots.size == 0:
            return
        ptrs = self.history_ptr[slots] % HISTORY_SLOTS
        self.action_history[slots, ptrs, 0] = actions
        self.action_history[slots, ptrs, 1] = rewards
        self.history_ptr[slots] = (ptrs + 1) % HISTORY_SLOTS

    def record_danger(
        self, slot: int, position: np.ndarray, severity: float, tick: int
    ) -> None:
        d = self.dimensions
        entries = self.danger[slot]
        target = 0
        oldest = float("inf")
        for i in range(DANGER_SLOTS):
            if entries[i, d + 1] < 0.0:
                target = i
                break
            if entries[i, d + 1] < oldest:
                oldest = entries[i, d + 1]
                target = i
        entries[target, :d] = position
        entries[target, d] = severity
        entries[target, d + 1] = float(tick)

    def decay_danger(self, alive_mask: np.ndarray, tick: int, max_age: int = 80) -> None:
        d = self.dimensions
        seen = self.danger[alive_mask, :, d + 1]
        expired = (seen >= 0.0) & ((tick - seen) > max_age)
        if not np.any(expired):
            return
        sub = self.danger[alive_mask]
        sub[expired] = 0.0
        sub[expired, d + 1] = -1.0
        self.danger[alive_mask] = sub

    def nearest_danger(
        self, slot: int, position: np.ndarray, tick: int, max_age: int = 60
    ) -> tuple[np.ndarray, float] | None:
        d = self.dimensions
        entries = self.danger[slot]
        best_dist = float("inf")
        best_pos: np.ndarray | None = None
        best_sev = 0.0
        for i in range(DANGER_SLOTS):
            seen = entries[i, d + 1]
            if seen < 0.0 or (tick - seen) > max_age:
                continue
            dist = float(np.linalg.norm(entries[i, :d] - position))
            if dist < best_dist:
                best_dist = dist
                best_pos = entries[i, :d].copy()
                best_sev = float(entries[i, d])
        if best_pos is None:
            return None
        return best_pos, best_sev
