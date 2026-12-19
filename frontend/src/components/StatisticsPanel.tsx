import { useSimulationStore } from "../stores/simulationStore";

function toSmoothPath(pts: readonly (readonly [number, number])[]): string {
  if (pts.length === 0) return "";
  if (pts.length === 1) return `M ${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
  let d = `M ${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(pts.length - 1, i + 2)];
    const cp1x = p1[0] + (p2[0] - p0[0]) / 6;
    const cp1y = p1[1] + (p2[1] - p0[1]) / 6;
    const cp2x = p2[0] - (p3[0] - p1[0]) / 6;
    const cp2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C ${cp1x.toFixed(1)},${cp1y.toFixed(1)} ${cp2x.toFixed(1)},${cp2y.toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
  }
  return d;
}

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
  const first = values.length > 0 ? values[0] : latest;
  const delta = latest - first;
  const min = values.length > 0 ? Math.min(...values) : 0;
  const max = values.length > 0 ? Math.max(...values) : 1;
  const mid = (min + max) * 0.5;
  const span = Math.max(1e-6, max - min);
  const slug = label.replace(/[^a-zA-Z0-9]/g, "");
  const gradId = `grad-${slug}`;
  const glowId = `glow-${slug}`;

  const w = 248;
  const h = 72;
  const padY = 8;
  const pts = values.map((v, idx) => {
    const x = values.length <= 1 ? w : (idx / (values.length - 1)) * w;
    const y = h - padY - ((v - min) / span) * (h - padY * 2);
    return [x, y] as const;
  });

  const linePath = toSmoothPath(pts);
  const areaPath =
    pts.length > 1 ? `${linePath} L ${w.toFixed(1)},${h} L 0,${h} Z` : "";
  const lastPt = pts.length > 0 ? pts[pts.length - 1] : null;
  const deltaPositive = delta >= 0;

  return (
    <div className="relative overflow-hidden rounded-lg border border-white/10 bg-gradient-to-b from-slate-900/90 to-slate-950/95 p-2.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]">
      <div className="mb-1.5 flex items-center justify-between">
        <div className="flex items-center gap-1.5">
          <span
            className="h-2 w-2 rounded-full shadow-sm"
            style={{ backgroundColor: color, boxShadow: `0 0 8px ${color}` }}
          />
          <span className="text-[11px] font-semibold tracking-wide text-slate-200">{label}</span>
        </div>
        <div className="flex items-center gap-1.5 font-mono text-[11px]">
          {values.length > 1 && Math.abs(delta) > 1e-4 && (
            <span
              className={`rounded px-1 py-0.5 text-[9px] font-medium ${
                deltaPositive
                  ? "bg-emerald-500/15 text-emerald-300"
                  : "bg-rose-500/15 text-rose-300"
              }`}
            >
              {deltaPositive ? "+" : ""}
              {delta.toFixed(1)}
            </span>
          )}
          <span className="font-bold" style={{ color }}>
            {latest.toFixed(2)}
            {unit}
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="h-[68px] w-full overflow-visible">
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.48" />
            <stop offset="65%" stopColor={color} stopOpacity="0.14" />
            <stop offset="100%" stopColor={color} stopOpacity="0.0" />
          </linearGradient>
          <filter id={glowId} x="-10%" y="-20%" width="120%" height="140%">
            <feGaussianBlur stdDeviation="2.2" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Horizontal dashed telemetry gridlines */}
        {[0.2, 0.5, 0.8].map((frac) => (
          <line
            key={frac}
            x1="0"
            y1={h * frac}
            x2={w}
            y2={h * frac}
            stroke="rgba(148,163,184,0.16)"
            strokeDasharray="3 4"
            strokeWidth="0.75"
          />
        ))}

        {values.length > 1 && (
          <>
            <path d={areaPath} fill={`url(#${gradId})`} />
            <path
              d={linePath}
              fill="none"
              stroke={color}
              strokeWidth="2.2"
              strokeLinecap="round"
              filter={`url(#${glowId})`}
            />
          </>
        )}

        {lastPt && (
          <>
            <circle cx={lastPt[0]} cy={lastPt[1]} r="5" fill={color} opacity="0.24" />
            <circle
              cx={lastPt[0]}
              cy={lastPt[1]}
              r="2.6"
              fill="#f8fafc"
              stroke={color}
              strokeWidth="1.5"
            />
          </>
        )}
      </svg>

      <div className="mt-1 flex justify-between font-mono text-[9px] text-slate-400">
        <span>MIN {min.toFixed(1)}</span>
        <span>MID {mid.toFixed(1)}</span>
        <span>MAX {max.toFixed(1)}</span>
      </div>
    </div>
  );
}

export function StatisticsPanel() {
  const metrics = useSimulationStore((s) => s.metrics);
  const history = useSimulationStore((s) => s.history);

  const kpis = [
    { k: "Population", v: metrics.alive_count, accent: "text-sky-300" },
    { k: "Independent", v: metrics.independent_agents ?? metrics.alive_count, accent: "text-slate-200" },
    { k: "Active Groups", v: metrics.group_count ?? 0, accent: "text-emerald-300" },
    { k: "Avg Grp Size", v: (metrics.mean_group_size ?? 0).toFixed(2), accent: "text-teal-300" },
    { k: "Lineages", v: metrics.distinct_lineages ?? 0, accent: "text-amber-300" },
    { k: "Free-Riders", v: `${((metrics.cheater_ratio ?? 0) * 100).toFixed(0)}%`, accent: "text-rose-300" },
    { k: "Births", v: metrics.total_births ?? 0, accent: "text-cyan-300" },
    { k: "Deaths", v: metrics.total_deaths ?? 0, accent: "text-slate-400" },
  ];

  return (
    <div className="flex flex-col gap-3 rounded-xl border border-white/10 bg-slate-900/70 p-3 backdrop-blur-md shadow-xl">
      <div className="flex items-center justify-between border-b border-white/10 pb-2">
        <h2 className="text-[11px] font-bold uppercase tracking-[0.14em] text-sky-400">
          Live Tactical Telemetry
        </h2>
        <span className="rounded bg-sky-500/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-sky-300">
          {history.length} SAMPLES
        </span>
      </div>

      <div className="grid grid-cols-2 gap-1.5">
        {kpis.map((item) => (
          <div
            key={item.k}
            className="flex items-center justify-between rounded-md border border-white/5 bg-slate-950/70 px-2 py-1.5"
          >
            <span className="text-[10px] uppercase tracking-wider text-slate-400">{item.k}</span>
            <span className={`font-mono text-xs font-semibold ${item.accent}`}>{item.v}</span>
          </div>
        ))}
      </div>

      <AreaGraph
        label="Population"
        values={history.map((p) => p.alive_count)}
        color="#38bdf8"
      />
      <AreaGraph
        label="Mean Energy"
        values={history.map((p) => p.mean_energy ?? 0)}
        color="#34d399"
      />
      <AreaGraph
        label="Behavior Entropy"
        unit=" b"
        values={history.map((p) => p.behavior_entropy ?? 0)}
        color="#c084fc"
      />
      <AreaGraph
        label="Distinct Lineages"
        values={history.map((p) => p.distinct_lineages ?? 0)}
        color="#fbbf24"
      />
    </div>
  );
}
