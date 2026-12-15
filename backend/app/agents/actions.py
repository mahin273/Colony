from __future__ import annotations

from enum import IntEnum


class ActionType(IntEnum):
    SEEK_FOOD = 0
    SEEK_HEAVY = 1
    EXPLORE = 2
    FLEE = 3
    REST = 4
    JOIN_GROUP = 5
    LEAVE_GROUP = 6
    SHARE = 7
    FOLLOW_TRAIL = 8


NUM_ACTIONS = 9

ACTION_NAMES: tuple[str, ...] = (
    "SEEK_FOOD",
    "SEEK_HEAVY",
    "EXPLORE",
    "FLEE",
    "REST",
    "JOIN_GROUP",
    "LEAVE_GROUP",
    "SHARE",
    "FOLLOW_TRAIL",
)
