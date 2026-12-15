export interface QuantizedAgent {
  id: number;
  pos: number[];
  energy: number;
  action: number;
  group_id: number;
  generation: number;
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
  shared_pool: number;
  cohesion: number;
  stability: number;
  reputation: number;
  membership_policy: string;
  historical_performance: number;
  join_count: number;
  leave_count: number;
  expel_count: number;
  heavy_wins: number;
  cheater_ratio: number;
  mean_contribution_ema: number;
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

export interface LayerVisibility {
  agents: boolean;
  resources: boolean;
  bounds: boolean;
  grid: boolean;
  zSlice: boolean;
}
