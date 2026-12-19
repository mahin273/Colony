export interface QuantizedAgent {
  id: number;
  pos: number[];
  energy: number;
  action: number;
  group_id: number;
  generation: number;
  lineage_id?: number;
  hue?: number;
}

export interface QuantizedResource {
  id: number;
  type: number; // 0 = basic, 1 = rare, 2 = heavy
  pos: number[];
  quantity: number;
  max_capacity: number;
  progress: number;
}

export interface GroupSummary {
  id: number;
  creation_tick: number;
  member_ids: number[];
  member_count: number;
  centroid: number[];
  radius?: number;
  shared_pool: number;
  cohesion: number;
  stability: number;
  reputation: number;
  membership_policy: string;
  org_structure?: string;
  leader_id?: number | null;
  historical_performance: number;
  join_count: number;
  leave_count: number;
  expel_count: number;
  heavy_wins: number;
  cheater_ratio: number;
  mean_contribution_ema: number;
}

export interface QuantizedObstacle {
  id: number;
  kind: string;
  pos: number[];
  radius: number;
}

export interface QuantizedHazard {
  id: number;
  pos: number[];
  radius: number;
}

export interface QuantizedPheromone {
  pos: number[];
  intensity: number;
}

export interface QuantizedTerritory {
  pos: number[];
  group_id: number;
  strength: number;
}

export interface SimEvent {
  tick: number;
  event_type: string;
  metadata: Record<string, unknown>;
}

export interface AutoHighlight {
  tick: number;
  kind: string;
  title: string;
  metadata: Record<string, unknown>;
}

export interface EvolutionPoint {
  tick: number;
  alive_count: number;
  mean_energy?: number;
  group_count?: number;
  cheater_ratio?: number;
  distinct_lineages?: number;
  behavior_entropy?: number;
  genome_distance_mean?: number;
}

export interface SimulationMetrics {
  tick: number;
  alive_count: number;
  mean_energy: number;
  total_resource: number;
  harvested_tick: number;
  cumulative_harvested: number;
  total_births?: number;
  total_deaths?: number;
  max_generation?: number;
  distinct_lineages?: number;
  group_count?: number;
  grouped_agents?: number;
  independent_agents?: number;
  mean_group_size?: number;
  cheater_ratio?: number;
}

export interface SimulationSnapshot {
  type: "simulation_snapshot";
  simulation_id: string;
  status: "idle" | "running" | "paused";
  tick: number;
  dimensions: 2 | 3;
  world_size: number[];
  agents: QuantizedAgent[];
  resources: QuantizedResource[];
  groups?: GroupSummary[];
  alliances?: number[][];
  obstacles?: QuantizedObstacle[];
  hazards?: QuantizedHazard[];
  pheromones?: QuantizedPheromone[];
  territories?: QuantizedTerritory[];
  events?: SimEvent[];
  highlights?: AutoHighlight[];
  history?: EvolutionPoint[];
  metrics: SimulationMetrics;
}

export interface WorldAgent {
  id: number;
  x: number;
  y: number;
  z: number;
  energy: number;
  action: number;
  group_id: number;
  generation: number;
  lineage_id: number;
  hue: number;
}

export interface WorldResource {
  id: number;
  type: number;
  x: number;
  y: number;
  z: number;
  quantity: number;
  max_capacity: number;
  progress: number;
}

export interface WorldObstacle {
  id: number;
  kind: string;
  x: number;
  y: number;
  z: number;
  radius: number;
}

export interface WorldHazard {
  id: number;
  x: number;
  y: number;
  z: number;
  radius: number;
}

export interface WorldPheromone {
  x: number;
  y: number;
  z: number;
  intensity: number;
}

export interface WorldTerritory {
  x: number;
  y: number;
  z: number;
  group_id: number;
  strength: number;
}

export interface DecisionBreakdown {
  agent_id: number;
  tick: number;
  action: number;
  action_name: string;
  actions?: string[];
  base_scores?: number[];
  modulation?: number[];
  final_scores?: number[];
  legality_mask?: boolean[];
  move_intensity?: number;
  pheromone_gate?: number;
}

export interface AgentFullDetail {
  id: number;
  alive: boolean;
  position: number[];
  velocity: number[];
  energy: number;
  age: number;
  health: number;
  group_id: number;
  generation: number;
  parent_id: number;
  root_lineage_id: number;
  offspring_count: number;
  lifetime_energy: number;
  contribution_ema: number;
  current_action: number;
  action_name: string;
  genes: Record<string, number>;
  food_memory: { pos: number[]; est_quantity: number; last_seen_tick: number }[];
  relationships: { other_id: number; trust: number; interaction_count: number; last_tick: number }[];
  action_history: { action: number; action_name: string; reward: number }[];
  decision_breakdown: DecisionBreakdown | null;
}

export interface AgentNeuralDetail {
  agent_id: number;
  enabled: boolean;
  layer_sizes: number[];
  activations: number[][];
  layer_stats: {
    layer_index: number;
    shape: number[];
    min: number;
    max: number;
    mean: number;
    std: number;
    weights: number[][];
  }[];
}

export type AgentColorMode = "lineage" | "action" | "group";

export interface LayerVisibility {
  terrain: boolean;
  city: boolean;
  vehicles: boolean;
  trueAltitude: boolean;
  agents: boolean;
  resources: boolean;
  heavyRings: boolean;
  groupHulls: boolean;
  pheromone: boolean;
  territory: boolean;
  obstacles: boolean;
  hazards: boolean;
  shadows: boolean;
  bounds: boolean;
  grid: boolean;
  zSlice: boolean;
}
