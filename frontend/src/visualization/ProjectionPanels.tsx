import { useEffect, useRef } from "react";
import { useSimulationStore } from "../stores/simulationStore";
import type { WorldAgent, WorldResource } from "../types/simulation";
import { terrainSampleAt, cityBuildingBoxes, cityZoneBounds } from "./terrain";
import { buildIslandRoadRoutes } from "./roadNetwork";

interface ProjectionCanvasProps {
  title: string;
  mode: "top" | "side";
  seed: number;
  agents: WorldAgent[];
  resources: WorldResource[];
  worldSize: [number, number, number];
  showAgents: boolean;
  showResources: boolean;
}

function ProjectionCanvas({
  title,
  mode,
  seed,
  agents,
  resources,
  worldSize,
  showAgents,
  showResources,
  showCity,
}: ProjectionCanvasProps & { showCity?: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const [sx, sy, sz] = worldSize;

    if (mode === "top") {
      // Smooth cartographic biome backdrop matching the 3D FBM terrain map
      const cols = 70;
      const rows = 52;
      const cw = w / cols;
      const ch = h / rows;
      for (let r = 0; r < rows; r++) {
        const wy = ((r + 0.5) / rows) * sy;
        for (let c = 0; c < cols; c++) {
          const wx = ((c + 0.5) / cols) * sx;
          const { rgb } = terrainSampleAt(wx, wy, sx, sy, seed, Boolean(showCity));
          ctx.fillStyle = `rgb(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])})`;
          ctx.fillRect(c * cw, r * ch, cw + 0.8, ch + 0.8);
        }
      }
      if (showCity) {
        const { cx, cy, half } = cityZoneBounds(sx, sy);
        const rx0 = ((cx - half) / sx) * w;
        const ry0 = ((cy - half) / sy) * h;
        const rw = ((half * 2) / sx) * w;
        const rh = ((half * 2) / sy) * h;
        ctx.fillStyle = "rgba(30, 41, 59, 0.72)";
        ctx.fillRect(rx0, ry0, rw, rh);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
        ctx.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {
          const lx = rx0 + (rw * i) / 4;
          const ly = ry0 + (rh * i) / 4;
          ctx.beginPath();
          ctx.moveTo(lx, ry0);
          ctx.lineTo(lx, ry0 + rh);
          ctx.moveTo(rx0, ly);
          ctx.lineTo(rx0 + rw, ly);
          ctx.stroke();
        }
        for (const b of cityBuildingBoxes(sx, sy, seed)) {
          ctx.fillStyle = "#94a3b8";
          ctx.fillRect(
            ((b.bx - b.hw) / sx) * w,
            ((b.by - b.hd) / sy) * h,
            ((b.hw * 2) / sx) * w,
            ((b.hd * 2) / sy) * h,
          );
        }
      }

      // Draw full island-wide highway routes across the entire map on GPS minimap
      const routes = buildIslandRoadRoutes(worldSize, seed, Boolean(showCity));
      for (const rt of routes) {
        ctx.beginPath();
        rt.points.forEach((pt, idx) => {
          const mx = (pt.x / sx) * w;
          const my = (pt.z / sy) * h;
          if (idx === 0) ctx.moveTo(mx, my);
          else ctx.lineTo(mx, my);
        });
        if (rt.closed) ctx.closePath();
        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 3.5;
        ctx.stroke();
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 1.25;
        ctx.stroke();
      }
    } else {
      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, "#0b1120");
      grad.addColorStop(1, "#132a1e");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
    }

    ctx.strokeStyle = "rgba(226, 232, 240, 0.16)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      ctx.beginPath();
      ctx.moveTo((w * i) / 4, 0);
      ctx.lineTo((w * i) / 4, h);
      ctx.moveTo(0, (h * i) / 4);
      ctx.lineTo(w, (h * i) / 4);
      ctx.stroke();
    }

    if (mode === "top") {
      ctx.fillStyle = "rgba(248, 250, 252, 0.55)";
      ctx.font = "9px monospace";
      const colsLabels = ["A", "B", "C", "D"];
      for (let i = 0; i < 4; i++) {
        ctx.fillText(`${colsLabels[i]}1`, (w * i) / 4 + 4, 10);
      }
    }

    const mapX = (x: number) => (x / sx) * w;
    const mapY = (y: number, z: number) =>
      mode === "top" ? (y / sy) * h : h - (z / sz) * h;

    if (showResources) {
      for (const r of resources) {
        const px = mapX(r.x);
        const py = mapY(r.y, r.z);
        if (r.type === 0) {
          // Green tree triangle marker
          ctx.fillStyle = "#4ade80";
          ctx.beginPath();
          ctx.moveTo(px, py - 3.5);
          ctx.lineTo(px + 3, py + 2.5);
          ctx.lineTo(px - 3, py + 2.5);
          ctx.closePath();
          ctx.fill();
        } else if (r.type === 1) {
          // Gold crystal diamond marker
          ctx.fillStyle = "#facc15";
          ctx.beginPath();
          ctx.moveTo(px, py - 3.5);
          ctx.lineTo(px + 3.2, py);
          ctx.lineTo(px, py + 3.5);
          ctx.lineTo(px - 3.2, py);
          ctx.closePath();
          ctx.fill();
        } else {
          // Magenta heavy monument square marker
          ctx.fillStyle = "#f472b6";
          ctx.fillRect(px - 3, py - 3, 6, 6);
        }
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
  }, [mode, seed, agents, resources, worldSize, showAgents, showResources, showCity]);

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
  const seed = useSimulationStore((s) => s.seed);
  const agents = useSimulationStore((s) => s.agents);
  const resources = useSimulationStore((s) => s.resources);
  const worldSize = useSimulationStore((s) => s.worldSize);
  const layers = useSimulationStore((s) => s.layers);

  return (
    <div className="flex flex-col gap-3">
      <ProjectionCanvas
        title="Top-Down Projection"
        mode="top"
        seed={seed}
        agents={agents}
        resources={resources}
        worldSize={worldSize}
        showAgents={layers.agents}
        showResources={layers.resources}
        showCity={layers.city}
      />
      <ProjectionCanvas
        title="Side Elevation Projection"
        mode="side"
        seed={seed}
        agents={agents}
        resources={resources}
        worldSize={worldSize}
        showAgents={layers.agents}
        showResources={layers.resources}
        showCity={layers.city}
      />
    </div>
  );
}
