from __future__ import annotations

import math
from dataclasses import dataclass

from app.core.config import (
    DecisionConfig,
    EnvironmentConfig,
    EvolutionConfig,
    PopulationConfig,
    SimulationConfig,
    SocialConfig,
    WorldConfig,
)
from app.experiments.ablation import make_instinct_ablation_configs

DEFAULT_METRIC_KEYS: tuple[str, ...] = (
    "alive_count",
    "mean_energy",
    "cumulative_harvested",
    "group_count",
    "mean_group_size",
    "independent_pct",
    "formation_rate",
    "dissolution_rate",
    "heavy_claims",
    "cheater_ratio",
    "distinct_lineages",
    "behavior_entropy",
    "vertical_stratification",
)


@dataclass(frozen=True)
class ExperimentSpec:
    id: str
    name: str
    question: str
    conditions: list[tuple[str, SimulationConfig]]
    default_ticks: int = 400
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS


def matched_2d_perception_radius(
    size_3d: tuple[float, float, float] = (1000.0, 1000.0, 300.0),
    r_3d: float = 110.0,
    size_2d: tuple[float, float] = (1000.0, 1000.0),
) -> float:
    """Compute 2D perception radius giving the same expected encounter fraction as 3D."""
    vol_3d = size_3d[0] * size_3d[1] * size_3d[2]
    area_2d = size_2d[0] * size_2d[1]
    frac_3d = (4.0 / 3.0) * math.pi * (r_3d**3) / vol_3d
    return math.sqrt(frac_3d * area_2d / math.pi)


def build_experiment_0(include_per_instinct: bool = False) -> ExperimentSpec:
    """Experiment 0: Instinct Ablation across R0, R1, N1, N2 (BC), H1, H2."""
    base_world = WorldConfig(size=(700.0, 700.0, 210.0), perception_radius=120.0)
    base_pop = PopulationConfig(initial=60, max=120)

    conditions: list[tuple[str, SimulationConfig]] = [
        (
            "R0_random",
            SimulationConfig(
                name="R0_random",
                world=base_world,
                population=base_pop,
                decision=DecisionConfig(arm="random"),
                evolution=EvolutionConfig(enabled=False),
            ),
        ),
        (
            "R1_instincts_only",
            SimulationConfig(
                name="R1_instincts_only",
                world=base_world,
                population=base_pop,
                decision=DecisionConfig(arm="instincts_only"),
                evolution=EvolutionConfig(enabled=False),
            ),
        ),
        (
            "N1_pure_nn",
            SimulationConfig(
                name="N1_pure_nn",
                world=base_world,
                population=base_pop,
                decision=DecisionConfig(arm="pure_nn"),
                evolution=EvolutionConfig(enabled=True),
            ),
        ),
        (
            "N2_pure_nn_bc",
            SimulationConfig(
                name="N2_pure_nn_bc",
                world=base_world,
                population=base_pop,
                decision=DecisionConfig(arm="pure_nn_bc"),
                evolution=EvolutionConfig(enabled=True),
            ),
        ),
        (
            "H1_hybrid",
            SimulationConfig(
                name="H1_hybrid",
                world=base_world,
                population=base_pop,
                decision=DecisionConfig(arm="hybrid"),
                evolution=EvolutionConfig(enabled=True),
            ),
        ),
        (
            "H2_hybrid_frozen",
            SimulationConfig(
                name="H2_hybrid_frozen",
                world=base_world,
                population=base_pop,
                decision=DecisionConfig(arm="hybrid_frozen"),
                evolution=EvolutionConfig(enabled=False),
            ),
        ),
    ]

    if include_per_instinct:
        inst_base = SimulationConfig(
            name="ablation",
            world=base_world,
            population=base_pop,
            decision=DecisionConfig(arm="instincts_only"),
            evolution=EvolutionConfig(enabled=False),
        )
        for label, cfg in make_instinct_ablation_configs(inst_base).items():
            if label != "full_instincts":
                conditions.append((label, cfg))

    return ExperimentSpec(
        id="exp_0",
        name="Experiment 0: Instinct Ablation",
        question="What does common sense contribute, and can evolution reach it without being given it?",
        conditions=conditions,
        default_ticks=350,
    )


def build_experiment_a() -> ExperimentSpec:
    """Experiment A: Individual vs Collective across scarcity and group formation."""
    conditions: list[tuple[str, SimulationConfig]] = []
    for label, grp_enabled in (("independent_only", False), ("collective_enabled", True)):
        for scarcity in (0.6, 1.0):
            conditions.append(
                (
                    f"{label}_scarcity_{scarcity}",
                    SimulationConfig(
                        name=f"{label}_scarcity_{scarcity}",
                        world=WorldConfig(size=(700.0, 700.0, 210.0), perception_radius=120.0),
                        population=PopulationConfig(initial=60, max=120),
                        social=SocialConfig(group_formation=grp_enabled),
                        environment=EnvironmentConfig(scarcity_level=scarcity),
                    ),
                )
            )
    return ExperimentSpec(
        id="exp_a",
        name="Experiment A: Individual vs Collective",
        question="Under which conditions does group membership improve performance?",
        conditions=conditions,
        default_ticks=400,
    )


def build_experiment_b() -> ExperimentSpec:
    """Experiment B: Group Formation (membership cost x scarcity phase diagram)."""
    conditions: list[tuple[str, SimulationConfig]] = []
    for cost in (0.0, 0.03, 0.08):
        for scarcity in (0.5, 0.85, 1.2):
            conditions.append(
                (
                    f"cost_{cost}_scarcity_{scarcity}",
                    SimulationConfig(
                        name=f"cost_{cost}_scarcity_{scarcity}",
                        world=WorldConfig(size=(700.0, 700.0, 210.0), perception_radius=120.0),
                        population=PopulationConfig(initial=60, max=120),
                        social=SocialConfig(membership_cost=cost, membership_policy="open"),
                        environment=EnvironmentConfig(scarcity_level=scarcity),
                    ),
                )
            )
    return ExperimentSpec(
        id="exp_b",
        name="Experiment B: Group Formation Phase Diagram",
        question="How do membership cost and resource scarcity affect group size?",
        conditions=conditions,
        default_ticks=400,
    )


def build_experiment_c() -> ExperimentSpec:
    """Experiment C: Group Stability and Free-Riding."""
    conditions: list[tuple[str, SimulationConfig]] = []
    for expulsion in (False, True):
        for policy in ("open", "trust_threshold"):
            conditions.append(
                (
                    f"expel_{int(expulsion)}_{policy}",
                    SimulationConfig(
                        name=f"expel_{int(expulsion)}_{policy}",
                        world=WorldConfig(size=(700.0, 700.0, 210.0), perception_radius=120.0),
                        population=PopulationConfig(initial=60, max=120),
                        social=SocialConfig(expulsion=expulsion, membership_policy=policy),
                    ),
                )
            )
    return ExperimentSpec(
        id="exp_c",
        name="Experiment C: Group Stability and Free-Riding",
        question="Which factors produce long-lasting groups, and do cheaters take over?",
        conditions=conditions,
        default_ticks=400,
    )


def build_experiment_d() -> ExperimentSpec:
    """Experiment D: Heavy-Node Cooperation Requirement Sweep."""
    conditions: list[tuple[str, SimulationConfig]] = []
    for k_req in (1, 2, 3, 4):
        conditions.append(
            (
                f"k_req_{k_req}",
                SimulationConfig(
                    name=f"k_req_{k_req}",
                    world=WorldConfig(
                        size=(700.0, 700.0, 210.0),
                        perception_radius=120.0,
                        heavy_k_req=k_req,
                    ),
                    population=PopulationConfig(initial=60, max=120),
                ),
            )
        )
    return ExperimentSpec(
        id="exp_d",
        name="Experiment D: Cooperation Requirement",
        question="How does heavy-node k_req shape social organization?",
        conditions=conditions,
        default_ticks=400,
    )


def build_experiment_e() -> ExperimentSpec:
    """Experiment E: Stigmergy (Pheromone On vs Off)."""
    conditions = [
        (
            f"pheromone_{'on' if enabled else 'off'}",
            SimulationConfig(
                name=f"pheromone_{'on' if enabled else 'off'}",
                world=WorldConfig(
                    size=(700.0, 700.0, 210.0),
                    perception_radius=120.0,
                    pheromone_enabled=enabled,
                ),
                population=PopulationConfig(initial=60, max=120),
            ),
        )
        for enabled in (False, True)
    ]
    return ExperimentSpec(
        id="exp_e",
        name="Experiment E: Stigmergy",
        question="Does pheromone signaling improve coordination without direct communication?",
        conditions=conditions,
        default_ticks=400,
    )


def build_experiment_f() -> ExperimentSpec:
    """Experiment F: Dimensionality (2D vs 3D with matched encounter density)."""
    r3 = 110.0
    size_3d = (1000.0, 1000.0, 300.0)
    size_2d = (1000.0, 1000.0)
    r2 = matched_2d_perception_radius(size_3d=size_3d, r_3d=r3, size_2d=size_2d)

    conditions = [
        (
            "dim_2d_matched",
            SimulationConfig(
                name="dim_2d_matched",
                obs_version="obs_v1",
                world=WorldConfig(
                    dimensions=2,
                    size=size_2d,
                    perception_radius=r2,
                ),
                population=PopulationConfig(initial=80, max=160),
                social=SocialConfig(interaction_radius=r2 * 0.75),
            ),
        ),
        (
            "dim_3d_default",
            SimulationConfig(
                name="dim_3d_default",
                obs_version="obs_v2",
                world=WorldConfig(
                    dimensions=3,
                    size=size_3d,
                    perception_radius=r3,
                ),
                population=PopulationConfig(initial=80, max=160),
                social=SocialConfig(interaction_radius=r3 * 0.75),
            ),
        ),
    ]
    return ExperimentSpec(
        id="exp_f",
        name="Experiment F: Dimensionality (2D vs 3D Density-Matched)",
        question="Does the third dimension change group formation, cooperation, or survival?",
        conditions=conditions,
        default_ticks=400,
    )


def build_experiment_g() -> ExperimentSpec:
    """Experiment G: Vertical Stratification."""
    conditions: list[tuple[str, SimulationConfig]] = []
    for climb in (1.0, 2.0):
        for strat in (False, True):
            conditions.append(
                (
                    f"climb_{climb}_strat_{int(strat)}",
                    SimulationConfig(
                        name=f"climb_{climb}_strat_{int(strat)}",
                        world=WorldConfig(
                            dimensions=3,
                            size=(700.0, 700.0, 240.0),
                            perception_radius=120.0,
                            climb_cost=climb,
                            altitude_stratification=strat,
                        ),
                        population=PopulationConfig(initial=60, max=120),
                    ),
                )
            )
    return ExperimentSpec(
        id="exp_g",
        name="Experiment G: Vertical Stratification",
        question="Do agents and groups separate into vertical niches?",
        conditions=conditions,
        default_ticks=400,
    )


def build_experiment_h() -> ExperimentSpec:
    """Experiment H: Extensions (Leadership Structures, Communication, Hazards)."""
    conditions: list[tuple[str, SimulationConfig]] = []
    for org in ("leaderless", "centralized", "representative", "distributed"):
        conditions.append(
            (
                f"org_{org}",
                SimulationConfig(
                    name=f"org_{org}",
                    world=WorldConfig(
                        size=(700.0, 700.0, 210.0),
                        perception_radius=120.0,
                        communication_enabled=True,
                        hazards_enabled=True,
                        hazard_count=3,
                    ),
                    population=PopulationConfig(initial=60, max=120),
                    social=SocialConfig(
                        org_structure=org,  # type: ignore[arg-type]
                        merge_groups_enabled=True,
                        alliances_enabled=True,
                    ),
                ),
            )
        )
    return ExperimentSpec(
        id="exp_h",
        name="Experiment H: Extensions (Org, Comms, Alliances, Hazards)",
        question="How do leadership structures, alliances, communication, and hazards affect group survival?",
        conditions=conditions,
        default_ticks=300,
    )


SCENARIO_BUILDERS = {
    "exp_0": build_experiment_0,
    "exp_a": build_experiment_a,
    "exp_b": build_experiment_b,
    "exp_c": build_experiment_c,
    "exp_d": build_experiment_d,
    "exp_e": build_experiment_e,
    "exp_f": build_experiment_f,
    "exp_g": build_experiment_g,
    "exp_h": build_experiment_h,
}


def get_experiment_spec(experiment_id: str) -> ExperimentSpec:
    builder = SCENARIO_BUILDERS.get(experiment_id)
    if builder is None:
        raise ValueError(
            f"Unknown experiment '{experiment_id}'. Available: {list(SCENARIO_BUILDERS)}"
        )
    return builder()
