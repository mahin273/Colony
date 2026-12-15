import { useSimulationStore } from "../stores/simulationStore";

export function TimelinePanel() {
  const events = useSimulationStore((s) => s.events);
  const highlights = useSimulationStore((s) => s.highlights);

  return (
    <div className="flex flex-col gap-3">
      <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
        <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-amber-400">
          Auto-Highlights ({highlights.length})
        </h2>
        {highlights.length === 0 ? (
          <p className="text-xs text-slate-500">No notable milestones recorded yet.</p>
        ) : (
          <div className="flex max-h-40 flex-col gap-1.5 overflow-y-auto pr-1">
            {[...highlights].reverse().map((h, idx) => (
              <div
                key={`${h.tick}-${h.kind}-${idx}`}
                className="rounded border border-amber-500/20 bg-amber-950/20 px-2 py-1 text-xs"
              >
                <div className="flex justify-between font-mono text-[10px] text-amber-300">
                  <span>{h.kind}</span>
                  <span>t={h.tick}</span>
                </div>
                <div className="text-slate-200">{h.title}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
        <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          Event Timeline ({events.length})
        </h2>
        {events.length === 0 ? (
          <p className="text-xs text-slate-500">No events recorded yet.</p>
        ) : (
          <div className="flex max-h-64 flex-col gap-1 overflow-y-auto pr-1 font-mono text-[11px]">
            {[...events].reverse().map((ev, idx) => (
              <div
                key={`${ev.tick}-${ev.event_type}-${idx}`}
                className="flex items-start justify-between gap-2 rounded bg-slate-950/60 px-2 py-1 text-slate-300"
              >
                <span className="truncate text-sky-300">{ev.event_type}</span>
                <span className="shrink-0 text-slate-500">t={ev.tick}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
