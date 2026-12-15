import { useEffect, useRef } from "react";
import { useSimulationStore } from "../stores/simulationStore";
import type { WorldAgent, WorldResource } from "../types/simulation";

interface ProjectionCanvasProps {
  title: string;
  mode: "top" | "side";
  agents: WorldAgent[];
  resources: WorldResource[];
  worldSize: [number, number, number];
  showAgents: boolean;
  showResources: boolean;
}

function ProjectionCanvas({
  title,
  mode,
  agents,
  resources,
  worldSize,
  showAgents,
  showResources,
}: ProjectionCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      ctx.beginPath();
      ctx.moveTo((w * i) / 4, 0);
      ctx.lineTo((w * i) / 4, h);
      ctx.moveTo(0, (h * i) / 4);
      ctx.lineTo(w, (h * i) / 4);
      ctx.stroke();
    }

    const [sx, sy, sz] = worldSize;
    const mapX = (x: number) => (x / sx) * w;
    const mapY = (y: number, z: number) =>
      mode === "top" ? (y / sy) * h : h - (z / sz) * h;

    if (showResources) {
      for (const r of resources) {
        const px = mapX(r.x);
        const py = mapY(r.y, r.z);
        ctx.fillStyle = r.type === 0 ? "#22c55e" : r.type === 1 ? "#eab308" : "#ec4899";
        ctx.beginPath();
        ctx.arc(px, py, r.type === 2 ? 3.5 : 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (showAgents) {
      for (const a of agents) {
        const px = mapX(a.x);
        const py = mapY(a.y, a.z);
        ctx.fillStyle = a.energy < 30 ? "#f97316" : a.action === 0 ? "#38bdf8" : "#a78bfa";
        ctx.beginPath();
        ctx.arc(px, py, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }, [mode, agents, resources, worldSize, showAgents, showResources]);

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-2">
      <div className="mb-1.5 flex items-center justify-between text-xs font-medium text-slate-300">
        <span>{title}</span>
        <span className="text-[11px] text-slate-500">
          {mode === "top" ? "X × Y" : "X × Z (altitude)"}
        </span>
      </div>
      <canvas
        ref={canvasRef}
        width={280}
        height={mode === "top" ? 210 : 120}
        className="w-full rounded border border-slate-800"
      />
    </div>
  );
}

export function ProjectionPanels() {
  const agents = useSimulationStore((s) => s.agents);
  const resources = useSimulationStore((s) => s.resources);
  const worldSize = useSimulationStore((s) => s.worldSize);
  const layers = useSimulationStore((s) => s.layers);

  return (
    <div className="flex flex-col gap-3">
      <ProjectionCanvas
        title="Top-Down Projection"
        mode="top"
        agents={agents}
        resources={resources}
        worldSize={worldSize}
        showAgents={layers.agents}
        showResources={layers.resources}
      />
      <ProjectionCanvas
        title="Side Elevation Projection"
        mode="side"
        agents={agents}
        resources={resources}
        worldSize={worldSize}
        showAgents={layers.agents}
        showResources={layers.resources}
      />
    </div>
  );
}
