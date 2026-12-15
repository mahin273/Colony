import { useEffect } from "react";
import { ControlBar } from "./components/ControlBar";
import { GroupInspector } from "./components/GroupInspector";
import { useSimulationStore } from "./stores/simulationStore";
import { ProjectionPanels } from "./visualization/ProjectionPanels";
import { WorldScene } from "./visualization/WorldScene";
import type { LayerVisibility } from "./types/simulation";

const LAYER_LABELS: { key: keyof LayerVisibility; label: string }[] = [
  { key: "agents", label: "Agents" },
  { key: "resources", label: "Resources" },
  { key: "bounds", label: "World Bounds" },
  { key: "grid", label: "Floor Grid" },
  { key: "zSlice", label: "Z-Slice Plane" },
];

export function App() {
  const initSimulation = useSimulationStore((s) => s.initSimulation);
  const disconnect = useSimulationStore((s) => s.disconnect);
  const layers = useSimulationStore((s) => s.layers);
  const toggleLayer = useSimulationStore((s) => s.toggleLayer);
  const zSliceHeight = useSimulationStore((s) => s.zSliceHeight);
  const setZSliceHeight = useSimulationStore((s) => s.setZSliceHeight);
  const worldSize = useSimulationStore((s) => s.worldSize);

  useEffect(() => {
    void initSimulation();
    return () => disconnect();
  }, [initSimulation, disconnect]);

  return (
    <div className="flex h-screen flex-col bg-slate-950 text-slate-100">
      <ControlBar />

      <main className="flex min-h-0 flex-1">
        <section className="min-w-0 flex-1">
          <WorldScene />
        </section>

        <aside className="flex w-80 shrink-0 flex-col gap-4 overflow-y-auto border-l border-slate-800 bg-slate-900/50 p-3">
          <ProjectionPanels />
          <GroupInspector />

          <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
            <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Layers
            </h2>
            <div className="flex flex-col gap-1.5">
              {LAYER_LABELS.map(({ key, label }) => (
                <label
                  key={key}
                  className="flex cursor-pointer items-center justify-between text-xs text-slate-300"
                >
                  <span>{label}</span>
                  <input
                    type="checkbox"
                    checked={layers[key]}
                    onChange={() => toggleLayer(key)}
                    className="accent-sky-500"
                  />
                </label>
              ))}
            </div>

            {layers.zSlice && (
              <div className="mt-3 border-t border-slate-800 pt-2">
                <div className="mb-1 flex justify-between text-xs text-slate-400">
                  <span>Z-Slice Altitude</span>
                  <span className="font-mono">{zSliceHeight.toFixed(0)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={worldSize[2]}
                  value={zSliceHeight}
                  onChange={(e) => setZSliceHeight(Number(e.target.value))}
                  className="w-full accent-sky-500"
                />
              </div>
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}

export default App;
