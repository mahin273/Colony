import { useSimulationStore } from "../stores/simulationStore";

function valueToColor(val: number): string {
  const clamped = Math.max(-1, Math.min(1, val));
  if (clamped >= 0) {
    const intensity = Math.round(clamped * 200);
    return `rgb(30, ${90 + intensity}, 240)`;
  }
  const intensity = Math.round(-clamped * 200);
  return `rgb(${90 + intensity}, 60, 70)`;
}

export function NeuralViewer() {
  const neuralDetail = useSimulationStore((s) => s.neuralDetail);

  if (!neuralDetail) {
    return (
      <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3 text-xs text-slate-500">
        Select an agent to inspect its neural activations & weights.
      </div>
    );
  }

  if (!neuralDetail.enabled) {
    return (
      <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3 text-xs text-slate-400">
        Neural network disabled for current decision arm.
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2.5 rounded-lg border border-slate-800 bg-slate-900/70 p-3">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Neural Viewer (#{neuralDetail.agent_id})
        </h3>
        <span className="font-mono text-[10px] text-slate-400">
          {neuralDetail.layer_sizes.join(" → ")}
        </span>
      </div>

      <div className="flex flex-col gap-2">
        {neuralDetail.activations.map((layerActs, lIdx) => (
          <div key={lIdx} className="rounded bg-slate-950/60 p-1.5">
            <div className="mb-1 flex justify-between font-mono text-[10px] text-slate-400">
              <span>
                {lIdx === 0
                  ? "Input"
                  : lIdx === neuralDetail.activations.length - 1
                    ? "Output"
                    : `Hidden ${lIdx}`}
              </span>
              <span>n={layerActs.length}</span>
            </div>
            <div className="flex flex-wrap gap-0.5">
              {layerActs.map((act, nIdx) => (
                <div
                  key={nIdx}
                  title={`[${lIdx},${nIdx}] = ${act.toFixed(3)}`}
                  style={{ backgroundColor: valueToColor(act) }}
                  className="h-2.5 w-2.5 rounded-[2px]"
                />
              ))}
            </div>
          </div>
        ))}
      </div>

      <div className="flex flex-col gap-1 border-t border-slate-800 pt-2 font-mono text-[10px] text-slate-300">
        <span className="font-sans text-[11px] font-semibold text-slate-400">
          Layer Weight Stats
        </span>
        {neuralDetail.layer_stats.map((ls) => (
          <div key={ls.layer_index} className="flex justify-between">
            <span>
              L{ls.layer_index} ({ls.shape[0]}×{ls.shape[1]})
            </span>
            <span>
              μ={ls.mean.toFixed(3)} σ={ls.std.toFixed(3)} [{ls.min.toFixed(2)}, {ls.max.toFixed(2)}]
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
