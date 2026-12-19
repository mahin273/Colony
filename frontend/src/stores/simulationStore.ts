import { create } from "zustand";
import type {
  AgentColorMode,
  AgentFullDetail,
  AgentNeuralDetail,
  AutoHighlight,
  EvolutionPoint,
  GroupSummary,
  LayerVisibility,
  SimEvent,
  SimulationMetrics,
  SimulationSnapshot,
  WorldAgent,
  WorldHazard,
  WorldObstacle,
  WorldPheromone,
  WorldResource,
  WorldTerritory,
} from "../types/simulation";

interface SimulationStore {
  simulationId: string | null;
  status: "idle" | "running" | "paused";
  connected: boolean;
  error: string | null;
  seed: number;
  speedMultiplier: number;
  mapSize: 3200 | 6000 | 9600;
  dimensions: 2 | 3;
  worldSize: [number, number, number];
  agents: WorldAgent[];
  resources: WorldResource[];
  groups: GroupSummary[];
  obstacles: WorldObstacle[];
  hazards: WorldHazard[];
  pheromones: WorldPheromone[];
  territories: WorldTerritory[];
  events: SimEvent[];
  highlights: AutoHighlight[];
  history: EvolutionPoint[];
  metrics: SimulationMetrics;
  layers: LayerVisibility;
  colorMode: AgentColorMode;
  zSliceHeight: number;
  selectedAgentId: number | null;
  selectedGroupId: number | null;
  followAgent: boolean;
  agentDetail: AgentFullDetail | null;
  neuralDetail: AgentNeuralDetail | null;
  ws: WebSocket | null;

  setSeed: (seed: number) => void;
  setMapSize: (size: 3200 | 6000 | 9600) => void;
  setZSliceHeight: (z: number) => void;
  setColorMode: (mode: AgentColorMode) => void;
  setFollowAgent: (follow: boolean) => void;
  selectAgent: (agentId: number | null) => void;
  selectGroup: (groupId: number | null) => void;
  toggleLayer: (key: keyof LayerVisibility) => void;
  initSimulation: (seed?: number, overrideMapSize?: 3200 | 6000 | 9600) => Promise<void>;
  start: () => Promise<void>;
  pause: () => Promise<void>;
  resume: () => Promise<void>;
  stepOnce: () => Promise<void>;
  reset: () => Promise<void>;
  setSpeed: (multiplier: number) => Promise<void>;
  fetchAgentInspection: (agentId: number) => Promise<void>;
  applyIntervention: (type: string, parameters?: Record<string, unknown>) => Promise<void>;
  disconnect: () => void;
}

const DEFAULT_METRICS: SimulationMetrics = {
  tick: 0,
  alive_count: 0,
  mean_energy: 0,
  total_resource: 0,
  harvested_tick: 0,
  cumulative_harvested: 0,
};

function dequantize(
  q: number[],
  worldSize: [number, number, number],
  dims: 2 | 3,
): [number, number, number] {
  const x = ((q[0] ?? 0) / 65535) * worldSize[0];
  const y = ((q[1] ?? 0) / 65535) * worldSize[1];
  const z = dims === 3 ? ((q[2] ?? 0) / 65535) * worldSize[2] : 0;
  return [x, y, z];
}

function normalizeWorldSize(raw: number[], dims: 2 | 3): [number, number, number] {
  return [raw[0] ?? 1000, raw[1] ?? 1000, dims === 3 ? (raw[2] ?? 300) : 10];
}

function applySnapshot(snap: SimulationSnapshot, prevHistory: EvolutionPoint[] = []) {
  const worldSize = normalizeWorldSize(snap.world_size, snap.dimensions);
  const agents: WorldAgent[] = snap.agents.map((a) => {
    const [x, y, z] = dequantize(a.pos, worldSize, snap.dimensions);
    return {
      id: a.id,
      x,
      y,
      z,
      energy: a.energy,
      action: a.action,
      group_id: a.group_id,
      generation: a.generation,
      lineage_id: a.lineage_id ?? a.id,
      hue: a.hue ?? ((a.id * 0.61803398875) % 1.0),
    };
  });
  const resources: WorldResource[] = snap.resources.map((r) => {
    const [x, y, z] = dequantize(r.pos, worldSize, snap.dimensions);
    return {
      id: r.id,
      type: r.type,
      x,
      y,
      z,
      quantity: r.quantity,
      max_capacity: r.max_capacity,
      progress: r.progress,
    };
  });
  const obstacles: WorldObstacle[] = (snap.obstacles ?? []).map((o) => {
    const [x, y, z] = dequantize(o.pos, worldSize, snap.dimensions);
    return { id: o.id, kind: o.kind, x, y, z, radius: o.radius };
  });
  const hazards: WorldHazard[] = (snap.hazards ?? []).map((h) => {
    const [x, y, z] = dequantize(h.pos, worldSize, snap.dimensions);
    return { id: h.id, x, y, z, radius: h.radius };
  });
  const pheromones: WorldPheromone[] = (snap.pheromones ?? []).map((p) => {
    const [x, y, z] = dequantize(p.pos, worldSize, snap.dimensions);
    return { x, y, z, intensity: p.intensity };
  });
  const territories: WorldTerritory[] = (snap.territories ?? []).map((t) => {
    const [x, y, z] = dequantize(t.pos, worldSize, snap.dimensions);
    return { x, y, z, group_id: t.group_id, strength: t.strength };
  });

  const backendHist = snap.history ?? [];
  let liveEntropy = backendHist.at(-1)?.behavior_entropy ?? prevHistory.at(-1)?.behavior_entropy ?? 0;
  if (agents.length > 0) {
    const counts = new Float64Array(9);
    for (const ag of agents) counts[ag.action % 9] += 1;
    let h = 0;
    for (let i = 0; i < 9; i++) {
      if (counts[i] > 0) {
        const p = counts[i] / agents.length;
        h -= p * Math.log2(p);
      }
    }
    liveEntropy = h;
  }

  const livePt: EvolutionPoint = {
    tick: snap.metrics.tick,
    alive_count: snap.metrics.alive_count,
    mean_energy: snap.metrics.mean_energy,
    group_count: snap.metrics.group_count,
    cheater_ratio: snap.metrics.cheater_ratio,
    distinct_lineages: snap.metrics.distinct_lineages,
    behavior_entropy: liveEntropy,
    genome_distance_mean:
      backendHist.at(-1)?.genome_distance_mean ?? prevHistory.at(-1)?.genome_distance_mean,
  };
  const mergedMap = new Map<number, EvolutionPoint>();
  const baseList = snap.metrics.tick === 0 ? [] : prevHistory;
  for (const p of baseList) mergedMap.set(p.tick, p);
  for (const p of backendHist) mergedMap.set(p.tick, p);
  mergedMap.set(livePt.tick, livePt);
  const mergedHistory = Array.from(mergedMap.values())
    .sort((a, b) => a.tick - b.tick)
    .slice(-240);

  return {
    dimensions: snap.dimensions,
    worldSize,
    agents,
    resources,
    groups: snap.groups ?? [],
    obstacles,
    hazards,
    pheromones,
    territories,
    events: snap.events ?? [],
    highlights: snap.highlights ?? [],
    history: mergedHistory,
    metrics: snap.metrics,
    status: snap.status,
  };
}

async function apiGet<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  return (await res.json()) as T;
}

async function apiPost<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  return (await res.json()) as T;
}

export const useSimulationStore = create<SimulationStore>((set, get) => ({
  simulationId: null,
  status: "idle",
  connected: false,
  error: null,
  seed: 12345,
  speedMultiplier: 1.0,
  mapSize: 6000,
  dimensions: 3,
  worldSize: [6000, 6000, 300],
  agents: [],
  resources: [],
  groups: [],
  obstacles: [],
  hazards: [],
  pheromones: [],
  territories: [],
  events: [],
  highlights: [],
  history: [],
  metrics: DEFAULT_METRICS,
  layers: {
    terrain: true,
    city: true,
    vehicles: true,
    trueAltitude: false,
    agents: true,
    resources: true,
    heavyRings: true,
    groupHulls: true,
    pheromone: true,
    territory: true,
    obstacles: true,
    hazards: true,
    shadows: true,
    bounds: true,
    grid: false,
    zSlice: false,
  },
  colorMode: "lineage",
  zSliceHeight: 150,
  selectedAgentId: null,
  selectedGroupId: null,
  followAgent: false,
  agentDetail: null,
  neuralDetail: null,
  ws: null,

  setSeed: (seed) => set({ seed }),
  setMapSize: (mapSize) => set({ mapSize }),
  setZSliceHeight: (zSliceHeight) => set({ zSliceHeight }),
  setColorMode: (colorMode) => set({ colorMode }),
  setFollowAgent: (followAgent) => set({ followAgent }),
  selectGroup: (selectedGroupId) => set({ selectedGroupId }),
  selectAgent: (selectedAgentId) => {
    set({ selectedAgentId, agentDetail: null, neuralDetail: null });
    if (selectedAgentId !== null) {
      void get().fetchAgentInspection(selectedAgentId);
    }
  },
  toggleLayer: (key) =>
    set((state) => ({
      layers: { ...state.layers, [key]: !state.layers[key] },
    })),

  disconnect: () => {
    const existing = get().ws;
    if (existing) existing.close();
    set({ ws: null, connected: false });
  },

  initSimulation: async (overrideSeed, overrideMapSize) => {
    const seed = overrideSeed ?? get().seed;
    const mapSize = overrideMapSize ?? get().mapSize;
    get().disconnect();
    try {
      set({ error: null, seed, mapSize, selectedAgentId: null, agentDetail: null, neuralDetail: null });
      const scale = mapSize / 1000;
      const created = await apiPost<{ id: string; speed_multiplier: number }>("/api/simulations", {
        seed,
        world: {
          size: [mapSize, mapSize, 300],
          terrain_physics: true,
          city_enabled: true,
          basic_nodes: Math.round(52 * Math.sqrt(scale)),
          rare_nodes: Math.round(14 * Math.sqrt(scale)),
          heavy_nodes: Math.round(12 * Math.sqrt(scale)),
          perception_radius: Math.round(145 + 18 * (scale - 1)),
        },
        population: {
          initial: 160,
          max: 500,
        },
        social: {
          interaction_radius: Math.round(105 + 10 * (scale - 1)),
        },
      });

      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${protocol}//${window.location.host}/ws/simulations/${created.id}`;
      const ws = new WebSocket(wsUrl);

      ws.onopen = () => set({ connected: true, error: null });
      ws.onclose = () => set({ connected: false });
      ws.onerror = () => set({ error: "WebSocket connection failed", connected: false });
      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data) as SimulationSnapshot;
        if (msg.type === "simulation_snapshot") {
          set((s) => applySnapshot(msg, s.history));
        }
      };

      set({
        simulationId: created.id,
        speedMultiplier: created.speed_multiplier,
        status: "idle",
        ws,
      });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  start: async () => {
    const id = get().simulationId;
    if (!id) return;
    try {
      const res = await apiPost<{ status: "idle" | "running" | "paused" }>(
        `/api/simulations/${id}/start`,
      );
      set({ status: res.status, error: null });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  pause: async () => {
    const id = get().simulationId;
    if (!id) return;
    try {
      const res = await apiPost<{ status: "idle" | "running" | "paused" }>(
        `/api/simulations/${id}/pause`,
      );
      set({ status: res.status, error: null });
      const sel = get().selectedAgentId;
      if (sel !== null) void get().fetchAgentInspection(sel);
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  resume: async () => {
    const id = get().simulationId;
    if (!id) return;
    try {
      const res = await apiPost<{ status: "idle" | "running" | "paused" }>(
        `/api/simulations/${id}/resume`,
      );
      set({ status: res.status, error: null });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  stepOnce: async () => {
    const id = get().simulationId;
    if (!id) return;
    try {
      const snap = await apiPost<SimulationSnapshot>(`/api/simulations/${id}/step?steps=1`);
      set((s) => ({ ...applySnapshot(snap, s.history), error: null }));
      const sel = get().selectedAgentId;
      if (sel !== null) void get().fetchAgentInspection(sel);
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  reset: async () => {
    const id = get().simulationId;
    if (!id) return;
    try {
      const snap = await apiPost<SimulationSnapshot>(`/api/simulations/${id}/reset`);
      set({
        ...applySnapshot(snap),
        selectedAgentId: null,
        selectedGroupId: null,
        agentDetail: null,
        neuralDetail: null,
        error: null,
      });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  setSpeed: async (multiplier) => {
    const id = get().simulationId;
    if (!id) return;
    try {
      const res = await apiPost<{ speed_multiplier: number }>(
        `/api/simulations/${id}/speed`,
        { speed_multiplier: multiplier },
      );
      set({ speedMultiplier: res.speed_multiplier, error: null });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  fetchAgentInspection: async (agentId) => {
    const simId = get().simulationId;
    if (!simId) return;
    try {
      const [detail, neural] = await Promise.all([
        apiGet<AgentFullDetail>(`/api/simulations/${simId}/agents/${agentId}`),
        apiGet<AgentNeuralDetail>(`/api/simulations/${simId}/agents/${agentId}/neural`),
      ]);
      if (get().selectedAgentId === agentId) {
        set({ agentDetail: detail, neuralDetail: neural, error: null });
      }
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  applyIntervention: async (type, parameters = {}) => {
    const simId = get().simulationId;
    if (!simId) return;
    try {
      const res = await apiPost<{ snapshot: SimulationSnapshot }>(
        `/api/simulations/${simId}/interventions`,
        { type, parameters },
      );
      set({ ...applySnapshot(res.snapshot), error: null });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },
}));
