from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RNGStreams:
    """Isolated per-subsystem NumPy RNG generators derived from one SeedSequence."""

    seed: int
    world: np.random.Generator
    events: np.random.Generator
    decisions: np.random.Generator
    mutation: np.random.Generator
    social: np.random.Generator
    tiebreak: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int) -> "RNGStreams":
        root = np.random.SeedSequence(seed)
        children = root.spawn(6)
        return cls(
            seed=seed,
            world=np.random.default_rng(children[0]),
            events=np.random.default_rng(children[1]),
            decisions=np.random.default_rng(children[2]),
            mutation=np.random.default_rng(children[3]),
            social=np.random.default_rng(children[4]),
            tiebreak=np.random.default_rng(children[5]),
        )
