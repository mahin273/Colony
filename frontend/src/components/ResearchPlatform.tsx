import { useCallback, useEffect, useState } from "react";
import { useSimulationStore } from "../stores/simulationStore";
import { PhaseDiagramChart, type PhaseDiagramData } from "./PhaseDiagramChart";

interface ScenarioInfo {
  id: string;
  name: string;
  question: string;
}

interface ExperimentListItem {
  id: string;
  scenario_id: string;
  name: string;
  question: string;
  status: string;
  seeds_per_config: number;
  ticks: number;
}

interface ComparisonRow {
  condition: string;
  is_baseline: boolean;
  n: number;
  mean: number;
  sd: number;
  ci95_low: number;
  ci95_high: number;
  diff_vs_baseline: number;
  diff_ci95_low: number;
  diff_ci95_high: number;
  cohens_d: number;
  p_value: number;
}

interface ExperimentMetricsPayload {
  id: string;
  scenario_id: string;
  name: string;
  question: string;
  manifest: {
    engine_version: string;
    obs_version: string;
    network_version: string;
    base_config_hash: string;
    seeds_count: number;
    workers: number;
  };
  conditions: Record<string, Record<string, unknown>>;
}

const METRIC_OPTIONS = [
  "alive_count",
  "mean_energy",
  "cumulative_harvested",
  "group_count",
  "mean_group_size",
  "independent_pct",
  "formation_rate",
  "dissolution_rate",
  "heavy_claims",
  "cheater_ratio",
  "distinct_lineages",
  "behavior_entropy",
  "vertical_stratification",
];

export function ResearchPlatform({ onSwitchToObservatory }: { onSwitchToObservatory: () => void }) {
  const simulationId = useSimulationStore((s) => s.simulationId);
  const [scenarios, setScenarios] = useState<ScenarioInfo[]>([]);
  const [experiments, setExperiments] = useState<ExperimentListItem[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string | null>(null);
  const [expMetrics, setExpMetrics] = useState<ExperimentMetricsPayload | null>(null);
  const [baseline, setBaseline] = useState<string>("");
  const [metric, setMetric] = useState<string>("alive_count");
  const [comparisons, setComparisons] = useState<ComparisonRow[]>([]);
  const [diagram, setDiagram] = useState<PhaseDiagramData | null>(null);

  const [scenarioId, setScenarioId] = useState("exp_b");
  const [seeds, setSeeds] = useState(20);
  const [ticks, setTicks] = useState(120);
  const [workers, setWorkers] = useState(4);
  const [baseSeed, setBaseSeed] = useState(1000);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [replayStatus, setReplayStatus] = useState<string | null>(null);

  const loadExperiments = useCallback(async () => {
    const res = await fetch("/api/experiments");
    if (res.ok) {
      const list = (await res.json()) as ExperimentListItem[];
      setExperiments(list);
      if (list.length > 0 && !selectedExpId) {
        setSelectedExpId(list[list.length - 1].id);
      }
    }
  }, [selectedExpId]);

  useEffect(() => {
    void (async () => {
      try {
        const scRes = await fetch("/api/experiments/scenarios");
        if (scRes.ok) {
          setScenarios((await scRes.json()) as ScenarioInfo[]);
        }
        await loadExperiments();
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    })();
  }, [loadExperiments]);

  useEffect(() => {
    if (!selectedExpId) return;
    void (async () => {
      try {
        const mRes = await fetch(`/api/experiments/${selectedExpId}/metrics`);
        if (!mRes.ok) return;
        const mData = (await mRes.json()) as ExperimentMetricsPayload;
        setExpMetrics(mData);
        const condNames = Object.keys(mData.conditions);
        const activeBaseline = condNames.includes(baseline) ? baseline : (condNames[0] ?? "");
        if (activeBaseline !== baseline) setBaseline(activeBaseline);

        if (activeBaseline) {
          const [cmpRes, pdRes] = await Promise.all([
            fetch(
              `/api/experiments/${selectedExpId}/compare?baseline=${encodeURIComponent(activeBaseline)}&metric=${encodeURIComponent(metric)}`,
            ),
            fetch(
              `/api/experiments/${selectedExpId}/phase-diagram?metric=${encodeURIComponent(metric)}`,
            ),
          ]);
          if (cmpRes.ok) {
            const cmp = (await cmpRes.json()) as { comparisons: ComparisonRow[] };
            setComparisons(cmp.comparisons);
          }
          if (pdRes.ok) {
            const pd = (await pdRes.json()) as { diagram: PhaseDiagramData | null };
            setDiagram(pd.diagram);
          }
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    })();
  }, [selectedExpId, baseline, metric]);

  const handleRunExperiment = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await fetch("/api/experiments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario_id: scenarioId,
          seeds_per_config: seeds,
          ticks,
          workers,
          base_seed: baseSeed,
        }),
      });
      if (!res.ok) {
        throw new Error(await res.text());
      }
      const created = (await res.json()) as { id: string };
      await loadExperiments();
      setSelectedExpId(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const handleVerifyReplay = async () => {
    if (!simulationId) return;
    setReplayStatus("Exporting & replaying current simulation...");
    try {
      const traceRes = await fetch(`/api/simulations/${simulationId}/replay`);
      if (!traceRes.ok) throw new Error(await traceRes.text());
      const trace = (await traceRes.json()) as {
        config: unknown;
        target_tick: number;
        interventions: unknown[];
      };
      const replayRes = await fetch("/api/simulations/replay", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(trace),
      });
      if (!replayRes.ok) throw new Error(await replayRes.text());
      const replayed = (await replayRes.json()) as { id: string; state_hash: string };
      setReplayStatus(
        `Deterministic replay complete (tick ${trace.target_tick}, ${trace.interventions.length} interventions, hash=${replayed.state_hash.slice(0, 12)}…)`,
      );
    } catch (err) {
      setReplayStatus(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="flex flex-1 flex-col gap-4 overflow-y-auto bg-slate-950 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-900/80 p-4">
        <div>
          <h1 className="text-sm font-semibold text-sky-300">Research Platform</h1>
          <p className="text-xs text-slate-400">
            Configure multi-seed sweeps, compare against baselines with Welch t-tests & bootstrap 95% CIs, export JSON/CSV, and inspect phase diagrams.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={handleVerifyReplay}
            disabled={!simulationId}
            className="rounded border border-indigo-700/60 bg-indigo-950/50 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-900/60 disabled:opacity-40"
          >
            Replay Active Simulation
          </button>
          <button
            onClick={onSwitchToObservatory}
            className="rounded bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            Back to 3D Observatory
          </button>
        </div>
      </div>

      {replayStatus && (
        <div className="rounded border border-indigo-700/40 bg-indigo-950/30 px-3 py-2 font-mono text-xs text-indigo-200">
          {replayStatus}
        </div>
      )}

      {error && (
        <div className="rounded border border-rose-700/50 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="flex flex-col gap-3 rounded-lg border border-slate-800 bg-slate-900/70 p-4">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Configure & Run Experiment
          </h2>

          <label className="flex flex-col gap-1 text-xs text-slate-300">
            Scenario
            <select
              value={scenarioId}
              onChange={(e) => setScenarioId(e.target.value)}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100"
            >
              {scenarios.map((sc) => (
                <option key={sc.id} value={sc.id}>
                  {sc.name}
                </option>
              ))}
            </select>
          </label>

          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1 text-xs text-slate-300">
              Seeds / Config
              <input
                type="number"
                min={1}
                max={200}
                value={seeds}
                onChange={(e) => setSeeds(Math.max(1, Number(e.target.value) || 1))}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs"
              />
            </label>
            <label className="flex flex-col gap-1 text-xs text-slate-300">
              Ticks
              <input
                type="number"
                min={10}
                max={50000}
                value={ticks}
                onChange={(e) => setTicks(Math.max(10, Number(e.target.value) || 100))}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs"
              />
            </label>
            <label className="flex flex-col gap-1 text-xs text-slate-300">
              Workers
              <input
                type="number"
                min={1}
                max={16}
                value={workers}
                onChange={(e) => setWorkers(Math.max(1, Number(e.target.value) || 1))}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs"
              />
            </label>
            <label className="flex flex-col gap-1 text-xs text-slate-300">
              Base Seed
              <input
                type="number"
                value={baseSeed}
                onChange={(e) => setBaseSeed(Number(e.target.value) || 0)}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs"
              />
            </label>
          </div>

          <button
            onClick={handleRunExperiment}
            disabled={running}
            className="rounded bg-sky-600 px-3 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
          >
            {running ? "Running Sweep…" : "Run Reproducible Experiment"}
          </button>

          <div className="border-t border-slate-800 pt-3">
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Completed Runs ({experiments.length})
            </h3>
            <div className="flex max-h-48 flex-col gap-1.5 overflow-y-auto">
              {experiments.map((exp) => (
                <button
                  key={exp.id}
                  onClick={() => setSelectedExpId(exp.id)}
                  className={`flex items-center justify-between rounded px-2.5 py-1.5 text-left text-xs ${
                    selectedExpId === exp.id
                      ? "bg-sky-600/30 text-sky-200 ring-1 ring-sky-500/50"
                      : "bg-slate-800/70 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  <span className="truncate font-medium">{exp.name}</span>
                  <span className="ml-2 shrink-0 font-mono text-[10px] text-slate-400">
                    {exp.seeds_per_config}×{exp.ticks}t
                  </span>
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-4 lg:col-span-2">
          {!expMetrics ? (
            <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-6 text-xs text-slate-400">
              Run or select an experiment to view baseline comparisons, uncertainty intervals, and phase diagrams.
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                <div className="text-xs">
                  <div className="font-semibold text-slate-200">{expMetrics.name}</div>
                  <div className="font-mono text-[11px] text-slate-400">
                    v{expMetrics.manifest.engine_version} · {expMetrics.manifest.obs_version} · cfg=
                    {expMetrics.manifest.base_config_hash} · seeds={expMetrics.manifest.seeds_count}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <a
                    href={`/api/experiments/${expMetrics.id}/export?format=csv`}
                    className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
                  >
                    Export CSV
                  </a>
                  <a
                    href={`/api/experiments/${expMetrics.id}/export?format=json`}
                    className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
                  >
                    Export JSON
                  </a>
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                    Baseline Comparison & Uncertainty
                  </h3>
                  <div className="flex items-center gap-2 text-xs">
                    <select
                      value={baseline}
                      onChange={(e) => setBaseline(e.target.value)}
                      className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200"
                    >
                      {Object.keys(expMetrics.conditions).map((c) => (
                        <option key={c} value={c}>
                          Baseline: {c}
                        </option>
                      ))}
                    </select>
                    <select
                      value={metric}
                      onChange={(e) => setMetric(e.target.value)}
                      className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200"
                    >
                      {METRIC_OPTIONS.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full border-collapse font-mono text-[11px]">
                    <thead>
                      <tr className="border-b border-slate-800 text-left text-slate-400">
                        <th className="py-1.5 pr-2">Condition</th>
                        <th className="py-1.5 px-2">Mean ± SD</th>
                        <th className="py-1.5 px-2">95% CI</th>
                        <th className="py-1.5 px-2">Δ Baseline</th>
                        <th className="py-1.5 px-2">Cohen d</th>
                        <th className="py-1.5 pl-2">p-value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {comparisons.map((row) => (
                        <tr
                          key={row.condition}
                          className={`border-b border-slate-800/60 ${
                            row.is_baseline ? "bg-sky-950/30 text-sky-200" : "text-slate-200"
                          }`}
                        >
                          <td className="py-1.5 pr-2 font-medium">{row.condition}</td>
                          <td className="py-1.5 px-2">
                            {row.mean.toFixed(2)} ± {row.sd.toFixed(2)}
                          </td>
                          <td className="py-1.5 px-2">
                            [{row.ci95_low.toFixed(2)}, {row.ci95_high.toFixed(2)}]
                          </td>
                          <td className="py-1.5 px-2">
                            {row.is_baseline
                              ? "—"
                              : `${row.diff_vs_baseline >= 0 ? "+" : ""}${row.diff_vs_baseline.toFixed(2)}`}
                          </td>
                          <td className="py-1.5 px-2">
                            {row.is_baseline ? "—" : row.cohens_d.toFixed(2)}
                          </td>
                          <td className="py-1.5 pl-2">
                            {row.is_baseline ? "—" : row.p_value.toExponential(2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <PhaseDiagramChart diagram={diagram} />
            </>
          )}
        </div>
      </div>
    </div>
  );
}
