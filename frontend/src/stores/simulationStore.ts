import { create } from "zustand";
import type {
  GroupSummary,
  LayerVisibility,
  SimulationMetrics,
  SimulationSnapshot,
  WorldAgent,
  WorldResource,
} from "../types/simulation";

interface SimulationStore {
  simulationId: string | null;
  status: "idle" | "running" | "paused";
  connected: boolean;
  error: string | null;
  seed: number;
  speedMultiplier: number;
  dimensions: 2 | 3;
  worldSize: [number, number, number];
  agents: WorldAgent[];
  resources: WorldResource[];
  groups: GroupSummary[];
  metrics: SimulationMetrics;
  layers: LayerVisibility;
  zSliceHeight: number;
  ws: WebSocket | null;

  setSeed: (seed: number) => void;
  setZSliceHeight: (z: number) => void;
  toggleLayer: (key: keyof LayerVisibility) => void;
  initSimulation: (seed?: number) => Promise<void>;
  start: () => Promise<void>;
  pause: () => Promise<void>;
  resume: () => Promise<void>;
  stepOnce: () => Promise<void>;
  reset: () => Promise<void>;
  setSpeed: (multiplier: number) => Promise<void>;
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

function dequantize(q: number[], worldSize: [number, number, number], dims: 2 | 3): [number, number, number] {
  const x = ((q[0] ?? 0) / 65535) * worldSize[0];
  const y = ((q[1] ?? 0) / 65535) * worldSize[1];
  const z = dims === 3 ? ((q[2] ?? 0) / 65535) * worldSize[2] : 0;
  return [x, y, z];
}

function normalizeWorldSize(raw: number[], dims: 2 | 3): [number, number, number] {
  return [raw[0] ?? 1000, raw[1] ?? 1000, dims === 3 ? (raw[2] ?? 300) : 10];
}

function applySnapshot(snap: SimulationSnapshot): {
  dimensions: 2 | 3;
  worldSize: [number, number, number];
  agents: WorldAgent[];
  resources: WorldResource[];
  groups: GroupSummary[];
  metrics: SimulationMetrics;
  status: "idle" | "running" | "paused";
} {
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
  return {
    dimensions: snap.dimensions,
    worldSize,
    agents,
    resources,
    groups: snap.groups ?? [],
    metrics: snap.metrics,
    status: snap.status,
  };
}

async function apiPost<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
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
  dimensions: 3,
  worldSize: [1000, 1000, 300],
  agents: [],
  resources: [],
  groups: [],
  metrics: DEFAULT_METRICS,
  layers: {
    agents: true,
    resources: true,
    bounds: true,
    grid: true,
    zSlice: false,
  },
  zSliceHeight: 150,
  ws: null,

  setSeed: (seed) => set({ seed }),
  setZSliceHeight: (zSliceHeight) => set({ zSliceHeight }),
  toggleLayer: (key) =>
    set((state) => ({
      layers: { ...state.layers, [key]: !state.layers[key] },
    })),

  disconnect: () => {
    const existing = get().ws;
    if (existing) {
      existing.close();
    }
    set({ ws: null, connected: false });
  },

  initSimulation: async (overrideSeed) => {
    const seed = overrideSeed ?? get().seed;
    get().disconnect();
    try {
      set({ error: null, seed });
      const created = await apiPost<{ id: string; speed_multiplier: number }>("/api/simulations", {
        seed,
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
          set(applySnapshot(msg));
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
      set({ ...applySnapshot(snap), error: null });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  reset: async () => {
    const id = get().simulationId;
    if (!id) return;
    try {
      const snap = await apiPost<SimulationSnapshot>(`/api/simulations/${id}/reset`);
      set({ ...applySnapshot(snap), error: null });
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
}));
