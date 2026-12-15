import { useSimulationStore } from "../stores/simulationStore";

function Sparkline({
  label,
  values,
  color,
}: {
  label: string;
  values: number[];
  color: string;
}) {
  const latest = values.length > 0 ? values[values.length - 1] : 0;
  const min = values.length > 0 ? Math.min(...values) : 0;
  const max = values.length > 0 ? Math.max(...values) : 1;
  const span = Math.max(1e-6, max - min);

  const w = 240;
  const h = 42;
  const points = values
    .map((v, idx) => {
      const x = values.length <= 1 ? 0 : (idx / (values.length - 1)) * w;
      const y = h - ((v - min) / span) * (h - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="rounded border border-slate-800 bg-slate-950/60 p-2">
      <div className="mb-1 flex justify-between text-[11px]">
        <span className="text-slate-400">{label}</span>
        <span className="font-mono text-slate-200">{latest.toFixed(2)}</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-10 w-full">
        {values.length > 1 && (
          <polyline fill="none" stroke={color} strokeWidth="2" points={points} />
        )}
      </svg>
    </div>
  );
}

export function StatisticsPanel() {
  const metrics = useSimulationStore((s) => s.metrics);
  const history = useSimulationStore((s) => s.history);

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-slate-800 bg-slate-900/70 p-3">
      <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
        Live & Research Statistics
      </h2>

      <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] text-slate-300">
        <div className="rounded bg-slate-950/60 p-1.5">Pop: {metrics.alive_count}</div>
        <div className="rounded bg-slate-950/60 p-1.5">
          Indep: {metrics.independent_agents ?? metrics.alive_count}
        </div>
        <div className="rounded bg-slate-950/60 p-1.5">
          Groups: {metrics.group_count ?? 0}
        </div>
        <div className="rounded bg-slate-950/60 p-1.5">
          Avg Grp: {(metrics.mean_group_size ?? 0).toFixed(2)}
        </div>
        <div className="rounded bg-slate-950/60 p-1.5">
          Lineages: {metrics.distinct_lineages ?? 0}
        </div>
        <div className="rounded bg-slate-950/60 p-1.5">
          Cheaters: {((metrics.cheater_ratio ?? 0) * 100).toFixed(0)}%
        </div>
        <div className="rounded bg-slate-950/60 p-1.5">
          Births: {metrics.total_births ?? 0}
        </div>
        <div className="rounded bg-slate-950/60 p-1.5">
          Deaths: {metrics.total_deaths ?? 0}
        </div>
      </div>

      <Sparkline
        label="Population (History)"
        values={history.map((p) => p.alive_count)}
        color="#38bdf8"
      />
      <Sparkline
        label="Mean Energy"
        values={history.map((p) => p.mean_energy ?? 0)}
        color="#22c55e"
      />
      <Sparkline
        label="Behavior Entropy (bits)"
        values={history.map((p) => p.behavior_entropy ?? 0)}
        color="#a78bfa"
      />
      <Sparkline
        label="Distinct Lineages"
        values={history.map((p) => p.distinct_lineages ?? 0)}
        color="#facc15"
      />
    </div>
  );
}
