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

export interface SimulationMetrics {
  tick: number;
  alive_count: number;
  mean_energy: number;
  total_resource: number;
  harvested_tick: number;
  cumulative_harvested: number;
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
