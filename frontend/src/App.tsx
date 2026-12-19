import { useEffect, useState } from "react";
import { ControlBar } from "./components/ControlBar";
import { GodModePanel } from "./components/GodModePanel";
import { GroupInspector } from "./components/GroupInspector";
import { ResearchPlatform } from "./components/ResearchPlatform";
import { StatisticsPanel } from "./components/StatisticsPanel";
import { TimelinePanel } from "./components/TimelinePanel";
import { AgentInspector } from "./inspectors/AgentInspector";
import { NeuralViewer } from "./inspectors/NeuralViewer";
import { useSimulationStore } from "./stores/simulationStore";
import type { AgentColorMode, LayerVisibility } from "./types/simulation";
import { ProjectionPanels } from "./visualization/ProjectionPanels";
import { WorldScene } from "./visualization/WorldScene";

const LAYER_LABELS: { key: keyof LayerVisibility; label: string }[] = [
  { key: "terrain", label: "World Terrain & Ocean" },
  { key: "city", label: "City & Buildings" },
  { key: "vehicles", label: "Traffic & Boats" },
  { key: "trueAltitude", label: "True 3D Altitude" },
  { key: "agents", label: "Agents" },
  { key: "resources", label: "Resources" },
  { key: "heavyRings", label: "Heavy Progress Rings" },
  { key: "groupHulls", label: "Group Hulls" },
  { key: "pheromone", label: "Pheromone Cloud" },
  { key: "territory", label: "Territory Grid" },
  { key: "obstacles", label: "Obstacles" },
  { key: "hazards", label: "Hazards" },
  { key: "shadows", label: "Ground Shadows" },
  { key: "bounds", label: "World Bounds" },
  { key: "grid", label: "Floor Grid" },
  { key: "zSlice", label: "Z-Slice Plane" },
];

type SidebarTab = "overview" | "agent" | "timeline" | "stats" | "god";

export function App() {
  const [workspaceMode, setWorkspaceMode] = useState<"observatory" | "research">("observatory");
  const [tab, setTab] = useState<SidebarTab>("overview");
  const initSimulation = useSimulationStore((s) => s.initSimulation);
  const disconnect = useSimulationStore((s) => s.disconnect);
  const layers = useSimulationStore((s) => s.layers);
  const toggleLayer = useSimulationStore((s) => s.toggleLayer);
  const colorMode = useSimulationStore((s) => s.colorMode);
  const setColorMode = useSimulationStore((s) => s.setColorMode);
  const zSliceHeight = useSimulationStore((s) => s.zSliceHeight);
  const setZSliceHeight = useSimulationStore((s) => s.setZSliceHeight);
  const worldSize = useSimulationStore((s) => s.worldSize);
  const selectedAgentId = useSimulationStore((s) => s.selectedAgentId);

  useEffect(() => {
    void initSimulation();
    return () => disconnect();
  }, [initSimulation, disconnect]);

  useEffect(() => {
    if (selectedAgentId !== null) {
      setTab("agent");
    }
  }, [selectedAgentId]);

  return (
    <div className="flex h-screen flex-col bg-slate-950 text-slate-100">
      <ControlBar
        workspaceMode={workspaceMode}
        onChangeWorkspaceMode={setWorkspaceMode}
      />

      {workspaceMode === "research" ? (
        <ResearchPlatform onSwitchToObservatory={() => setWorkspaceMode("observatory")} />
      ) : (
        <main className="flex min-h-0 flex-1">
        <section className="min-w-0 flex-1">
          <WorldScene />
        </section>

        <aside className="flex w-96 shrink-0 flex-col border-l border-slate-800 bg-slate-900/50">
          <nav className="grid grid-cols-5 border-b border-slate-800 bg-slate-900/90 text-[11px] font-medium">
            {(
              [
                ["overview", "World"],
                ["agent", "Agent/NN"],
                ["timeline", "Events"],
                ["stats", "Stats"],
                ["god", "God"],
              ] as [SidebarTab, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                onClick={() => setTab(key)}
                className={`py-2 text-center transition ${
                  tab === key
                    ? "border-b-2 border-sky-400 text-sky-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="flex flex-1 flex-col gap-3 overflow-y-auto p-3">
            {tab === "overview" && (
              <>
                <ProjectionPanels />
                <GroupInspector />

                <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                  <div className="mb-2 flex items-center justify-between">
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Coloring & Layers
                    </h2>
                    <select
                      value={colorMode}
                      onChange={(e) => setColorMode(e.target.value as AgentColorMode)}
                      className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-xs text-slate-200"
                    >
                      <option value="lineage">Lineage Hue</option>
                      <option value="action">Action</option>
                      <option value="group">Group</option>
                    </select>
                  </div>
                  <div className="grid grid-cols-2 gap-x-3 gap-y-1.5">
                    {LAYER_LABELS.map(({ key, label }) => (
                      <label
                        key={key}
                        className="flex cursor-pointer items-center justify-between text-[11px] text-slate-300"
                      >
                        <span className="truncate">{label}</span>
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
              </>
            )}

            {tab === "agent" && (
              <>
                <AgentInspector />
                <NeuralViewer />
              </>
            )}

            {tab === "timeline" && <TimelinePanel />}
            {tab === "stats" && <StatisticsPanel />}
            {tab === "god" && <GodModePanel />}
          </div>
        </aside>
      </main>
      )}
    </div>
  );
}

export default App;
