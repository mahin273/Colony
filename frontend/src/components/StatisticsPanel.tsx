import { useSimulationStore } from "../stores/simulationStore";

function AreaGraph({
  label,
  values,
  color,
  unit = "",
}: {
  label: string;
  values: number[];
  color: string;
  unit?: string;
}) {
  const latest = values.length > 0 ? values[values.length - 1] : 0;
  const min = values.length > 0 ? Math.min(...values) : 0;
  const max = values.length > 0 ? Math.max(...values) : 1;
  const span = Math.max(1e-6, max - min);
  const gradId = `grad-${label.replace(/[^a-zA-Z0-9]/g, "")}`;

  const w = 240;
  const h = 54;
  const pts = values.map((v, idx) => {
    const x = values.length <= 1 ? 0 : (idx / (values.length - 1)) * w;
    const y = h - 6 - ((v - min) / span) * (h - 14);
    return [x, y] as const;
  });
  const linePoints = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const areaPoints =
    pts.length > 1
      ? `0,${h} ${linePoints} ${pts[pts.length - 1][0].toFixed(1)},${h}`
      : "";

  return (
    <div className="rounded-md border border-slate-700/70 bg-slate-950/75 p-2 shadow-inner">
      <div className="mb-1 flex items-center justify-between text-[11px]">
        <span className="font-medium text-slate-300">{label}</span>
        <span className="font-mono font-semibold" style={{ color }}>
          {latest.toFixed(2)}
          {unit}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-12 w-full">
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.45" />
            <stop offset="100%" stopColor={color} stopOpacity="0.02" />
          </linearGradient>
        </defs>
        <line x1="0" y1={h * 0.25} x2={w} y2={h * 0.25} stroke="#334155" strokeDasharray="3 3" strokeWidth="0.7" />
        <line x1="0" y1={h * 0.5} x2={w} y2={h * 0.5} stroke="#334155" strokeDasharray="3 3" strokeWidth="0.7" />
        <line x1="0" y1={h * 0.75} x2={w} y2={h * 0.75} stroke="#334155" strokeDasharray="3 3" strokeWidth="0.7" />
        {values.length > 1 && (
          <>
            <polygon fill={`url(#${gradId})`} points={areaPoints} />
            <polyline fill="none" stroke={color} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" points={linePoints} />
          </>
        )}
      </svg>
      <div className="mt-0.5 flex justify-between font-mono text-[9px] text-slate-500">
        <span>min {min.toFixed(1)}</span>
        <span>max {max.toFixed(1)}</span>
      </div>
    </div>
  );
}

export function StatisticsPanel() {
  const metrics = useSimulationStore((s) => s.metrics);
  const history = useSimulationStore((s) => s.history);

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-slate-800 bg-slate-900/75 p-3">
      <h2 className="text-xs font-semibold uppercase tracking-wider text-sky-400">
        Live & Research Telemetry
      </h2>

      <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] text-slate-200">
        <div className="rounded border border-slate-800 bg-slate-950/70 p-1.5">Pop: {metrics.alive_count}</div>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-1.5">
          Indep: {metrics.independent_agents ?? metrics.alive_count}
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-1.5">
          Groups: {metrics.group_count ?? 0}
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-1.5">
          Avg Grp: {(metrics.mean_group_size ?? 0).toFixed(2)}
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-1.5">
          Lineages: {metrics.distinct_lineages ?? 0}
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-1.5">
          Cheaters: {((metrics.cheater_ratio ?? 0) * 100).toFixed(0)}%
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-1.5">
          Births: {metrics.total_births ?? 0}
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-1.5">
          Deaths: {metrics.total_deaths ?? 0}
        </div>
      </div>

      <AreaGraph
        label="Population (History)"
        values={history.map((p) => p.alive_count)}
        color="#38bdf8"
      />
      <AreaGraph
        label="Mean Energy"
        values={history.map((p) => p.mean_energy ?? 0)}
        color="#22c55e"
      />
      <AreaGraph
        label="Behavior Entropy"
        unit=" b"
        values={history.map((p) => p.behavior_entropy ?? 0)}
        color="#a78bfa"
      />
      <AreaGraph
        label="Distinct Lineages"
        values={history.map((p) => p.distinct_lineages ?? 0)}
        color="#facc15"
      />
    </div>
  );
}
