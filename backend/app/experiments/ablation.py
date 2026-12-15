from __future__ import annotations

from app.agents.instincts import ALL_INSTINCT_IDS
from app.core.config import SimulationConfig


def make_instinct_ablation_configs(
    base_config: SimulationConfig,
    instinct_ids: tuple[str, ...] = ALL_INSTINCT_IDS,
) -> dict[str, SimulationConfig]:
    """Generate full-instinct baseline and leave-one-out ablation configs."""
    configs: dict[str, SimulationConfig] = {
        "full_instincts": base_config.model_copy(
            update={
                "decision": base_config.decision.model_copy(
                    update={"instincts_enabled": instinct_ids}
                )
            }
        )
    }
    for inst_id in instinct_ids:
        remaining = tuple(x for x in instinct_ids if x != inst_id)
        configs[f"without_{inst_id}"] = base_config.model_copy(
            update={
                "decision": base_config.decision.model_copy(
                    update={"instincts_enabled": remaining}
                )
            }
        )
    return configs
