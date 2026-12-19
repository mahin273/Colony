import { useSimulationStore } from "../stores/simulationStore";

const SPEED_PRESETS = [0.25, 0.5, 1, 2, 5, 10];

export function ControlBar({
  workspaceMode,
  onChangeWorkspaceMode,
}: {
  workspaceMode: "observatory" | "research";
  onChangeWorkspaceMode: (mode: "observatory" | "research") => void;
}) {
  const status = useSimulationStore((s) => s.status);
  const connected = useSimulationStore((s) => s.connected);
  const error = useSimulationStore((s) => s.error);
  const seed = useSimulationStore((s) => s.seed);
  const mapSize = useSimulationStore((s) => s.mapSize);
  const speedMultiplier = useSimulationStore((s) => s.speedMultiplier);
  const metrics = useSimulationStore((s) => s.metrics);
  const setSeed = useSimulationStore((s) => s.setSeed);
  const setMapSize = useSimulationStore((s) => s.setMapSize);
  const initSimulation = useSimulationStore((s) => s.initSimulation);
  const start = useSimulationStore((s) => s.start);
  const pause = useSimulationStore((s) => s.pause);
  const resume = useSimulationStore((s) => s.resume);
  const stepOnce = useSimulationStore((s) => s.stepOnce);
  const reset = useSimulationStore((s) => s.reset);
  const setSpeed = useSimulationStore((s) => s.setSpeed);

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/90 px-4 py-2.5">
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2">
          <span className="font-mono text-base font-semibold tracking-tight text-sky-400">
            colony.exe
          </span>
          <div className="flex rounded border border-slate-700 bg-slate-950 p-0.5 text-[11px]">
            <button
              onClick={() => onChangeWorkspaceMode("observatory")}
              className={`rounded px-2 py-0.5 font-medium ${
                workspaceMode === "observatory"
                  ? "bg-sky-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Observatory
            </button>
            <button
              onClick={() => onChangeWorkspaceMode("research")}
              className={`rounded px-2 py-0.5 font-medium ${
                workspaceMode === "research"
                  ? "bg-sky-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Research Lab
            </button>
          </div>
        </div>

        <span
          className={`flex items-center gap-1.5 text-xs ${
            connected ? "text-emerald-400" : "text-amber-400"
          }`}
        >
          <span
            className={`h-2 w-2 rounded-full ${
              connected ? "bg-emerald-400" : "bg-amber-400"
            }`}
          />
          {connected ? "Live WS" : "Disconnected"}
        </span>

        {error && (
          <span className="rounded bg-rose-950 px-2 py-0.5 text-xs text-rose-300">
            {error}
          </span>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <label className="flex items-center gap-1.5 text-xs text-slate-400">
          Map
          <select
            value={mapSize}
            onChange={(e) => {
              const nextSize = Number(e.target.value);
              setMapSize(nextSize);
              void initSimulation(seed, nextSize);
            }}
            className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-100"
          >
            <option value={3200}>10 km² City (3.2km)</option>
            <option value={6000}>36 km² Bay Area (6.0km)</option>
            <option value={8944}>80 km² Open World (8.94km)</option>
            <option value={12000}>144 km² Mega Continent (12km)</option>
          </select>
        </label>
        <label className="flex items-center gap-1.5 text-xs text-slate-400">
          Seed
          <input
            type="number"
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value) || 0)}
            className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-100"
          />
        </label>
        <button
          onClick={() => initSimulation(seed)}
          className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          New Seed
        </button>

        <div className="mx-1 h-4 w-px bg-slate-800" />

        {status === "running" ? (
          <button
            onClick={pause}
            className="rounded bg-amber-600 px-3 py-1 text-xs font-semibold text-white hover:bg-amber-500"
          >
            Pause
          </button>
        ) : (
          <button
            onClick={status === "paused" ? resume : start}
            className="rounded bg-emerald-600 px-3 py-1 text-xs font-semibold text-white hover:bg-emerald-500"
          >
            {status === "paused" ? "Resume" : "Start"}
          </button>
        )}

        <button
          onClick={stepOnce}
          className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          Step
        </button>
        <button
          onClick={reset}
          className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          Reset
        </button>

        <div className="mx-1 h-4 w-px bg-slate-800" />

        <div className="flex items-center gap-1">
          {SPEED_PRESETS.map((preset) => (
            <button
              key={preset}
              onClick={() => setSpeed(preset)}
              className={`rounded px-2 py-1 font-mono text-xs ${
                Math.abs(speedMultiplier - preset) < 0.01
                  ? "bg-sky-600 text-white"
                  : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              {preset}x
            </button>
          ))}
        </div>
      </div>

      <div className="flex items-center gap-4 font-mono text-xs text-slate-300">
        <span>Tick: {metrics.tick}</span>
        <span>Alive: {metrics.alive_count}</span>
        <span>Groups: {metrics.group_count ?? 0}</span>
        <span>Avg Energy: {metrics.mean_energy.toFixed(1)}</span>
        <span>World Food: {metrics.total_resource.toFixed(0)}</span>
      </div>
    </header>
  );
}
