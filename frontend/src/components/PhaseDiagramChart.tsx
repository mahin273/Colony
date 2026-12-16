interface PhaseDiagramCell {
  x: number;
  y: number;
  condition: string;
  mean: number;
  sd: number;
  ci95_low: number;
  ci95_high: number;
}

export interface PhaseDiagramData {
  metric: string;
  x_label: string;
  y_label: string;
  x_values: number[];
  y_values: number[];
  cells: PhaseDiagramCell[];
}

function interpolateHeatColor(t: number): string {
  const clamped = Math.max(0, Math.min(1, t));
  const r = Math.round(20 + clamped * 215);
  const g = Math.round(50 + (1 - Math.abs(clamped - 0.5) * 2) * 140);
  const b = Math.round(180 - clamped * 140);
  return `rgb(${r}, ${g}, ${b})`;
}

export function PhaseDiagramChart({ diagram }: { diagram: PhaseDiagramData | null }) {
  if (!diagram) {
    return (
      <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4 text-xs text-slate-400">
        Phase-diagram heatmap is available for 2-parameter grid experiments (e.g. Experiment A, B, C, G).
      </div>
    );
  }

  const means = diagram.cells.map((c) => c.mean);
  const minVal = Math.min(...means);
  const maxVal = Math.max(...means);
  const span = Math.max(1e-6, maxVal - minVal);

  const cellMap = new Map<string, PhaseDiagramCell>();
  for (const cell of diagram.cells) {
    cellMap.set(`${cell.x}:${cell.y}`, cell);
  }

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Phase Diagram ({diagram.x_label} × {diagram.y_label}) — {diagram.metric}
        </h3>
        <span className="font-mono text-[11px] text-slate-400">
          Range: [{minVal.toFixed(2)}, {maxVal.toFixed(2)}]
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="border-collapse font-mono text-xs">
          <thead>
            <tr>
              <th className="p-2 text-right text-slate-400">
                {diagram.x_label} \ {diagram.y_label}
              </th>
              {diagram.y_values.map((yv) => (
                <th key={yv} className="p-2 text-center text-slate-300">
                  {yv}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {diagram.x_values.map((xv) => (
              <tr key={xv}>
                <td className="p-2 text-right font-semibold text-slate-300">{xv}</td>
                {diagram.y_values.map((yv) => {
                  const cell = cellMap.get(`${xv}:${yv}`);
                  if (!cell) {
                    return (
                      <td key={yv} className="border border-slate-800 p-3 text-slate-600">
                        —
                      </td>
                    );
                  }
                  const t = (cell.mean - minVal) / span;
                  return (
                    <td
                      key={yv}
                      style={{ backgroundColor: interpolateHeatColor(t) }}
                      className="min-w-24 border border-slate-900 p-2.5 text-center text-white"
                      title={`${cell.condition}: ${cell.mean.toFixed(3)} ± ${cell.sd.toFixed(3)}`}
                    >
                      <div className="font-bold">{cell.mean.toFixed(2)}</div>
                      <div className="text-[10px] opacity-85">
                        [{cell.ci95_low.toFixed(1)}, {cell.ci95_high.toFixed(1)}]
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
