from __future__ import annotations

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

        # Update matching nearby memory slot if one exists.
        best_match = -1
        best_dist = match_radius
        for i in range(FOOD_SLOTS):
            if entries[i, d + 1] < 0.0:
                continue
            dist = float(np.linalg.norm(entries[i, :d] - position))
            if dist <= best_dist:
                best_dist = dist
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
            seen_tick = entries[i, d + 1]
            if seen_tick < 0.0:
                target_idx = i
                break
            age = max(0.0, float(tick) - seen_tick)
            score = entries[i, d] * float(np.exp(-self.food_decay * age))
            if score < lowest_score:
                lowest_score = score
                target_idx = i

        entries[target_idx, :d] = position
        entries[target_idx, d] = est_quantity
        entries[target_idx, d + 1] = float(tick)

    def clear_food_near(self, slot: int, position: np.ndarray, radius: float) -> None:
        d = self.dimensions
        entries = self.food[slot]
        for i in range(FOOD_SLOTS):
            if entries[i, d + 1] < 0.0:
                continue
            if float(np.linalg.norm(entries[i, :d] - position)) <= radius:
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

    def get_trust(self, slot: int, other_id: int) -> float:
        entries = self.relationships[slot]
        for i in range(REL_SLOTS):
            if int(entries[i, 0]) == other_id:
                return float(entries[i, 1])
        return NEUTRAL_TRUST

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

        if int(entries[target, 0]) != other_id:
            entries[target, 0] = float(other_id)
            entries[target, 1] = NEUTRAL_TRUST
            entries[target, 2] = 0.0

        entries[target, 1] = float(np.clip(entries[target, 1] + delta, 0.0, 1.0))
        entries[target, 2] += 1.0
        entries[target, 3] = float(tick)
        return float(entries[target, 1])

    def record_action(self, slot: int, action: int, reward: float) -> None:
        ptr = int(self.history_ptr[slot]) % HISTORY_SLOTS
        self.action_history[slot, ptr, 0] = float(action)
        self.action_history[slot, ptr, 1] = float(reward)
        self.history_ptr[slot] = (ptr + 1) % HISTORY_SLOTS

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
        if not np.any(alive_mask):
            return
        d = self.dimensions
        for slot in np.flatnonzero(alive_mask).tolist():
            for i in range(DANGER_SLOTS):
                seen = self.danger[slot, i, d + 1]
                if seen >= 0.0 and (tick - seen) > max_age:
                    self.danger[slot, i].fill(0.0)
                    self.danger[slot, i, d + 1] = -1.0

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
