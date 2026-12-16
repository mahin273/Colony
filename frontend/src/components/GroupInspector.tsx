import { useSimulationStore } from "../stores/simulationStore";

export function GroupInspector() {
  const groups = useSimulationStore((s) => s.groups);
  const metrics = useSimulationStore((s) => s.metrics);
  const selectedGroupId = useSimulationStore((s) => s.selectedGroupId);
  const selectGroup = useSimulationStore((s) => s.selectGroup);
  const selectAgent = useSimulationStore((s) => s.selectAgent);

  const selected =
    groups.find((g) => g.id === selectedGroupId) ?? (groups.length > 0 ? groups[0] : null);

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Groups ({groups.length})
        </h2>
        <span className="font-mono text-[11px] text-slate-400">
          Indep: {metrics.independent_agents ?? metrics.alive_count}
        </span>
      </div>

      {groups.length === 0 ? (
        <p className="text-xs text-slate-500">No active groups yet.</p>
      ) : (
        <div className="flex flex-col gap-2">
          <div className="flex max-h-28 flex-col gap-1 overflow-y-auto pr-1">
            {groups.map((grp) => (
              <button
                key={grp.id}
                onClick={() => selectGroup(grp.id)}
                className={`flex items-center justify-between rounded px-2 py-1 text-left font-mono text-xs ${
                  selected?.id === grp.id
                    ? "bg-sky-600/30 text-sky-200 ring-1 ring-sky-500/50"
                    : "bg-slate-800/70 text-slate-300 hover:bg-slate-800"
                }`}
              >
                <span>G#{grp.id}</span>
                <span>{grp.member_count} members</span>
                <span>{grp.shared_pool.toFixed(0)}E</span>
              </button>
            ))}
          </div>

          {selected && (
            <div className="flex flex-col gap-2 border-t border-slate-800 pt-2">
              <div className="grid grid-cols-2 gap-x-2 gap-y-1 font-mono text-[11px] text-slate-300">
                <span>Pool: {selected.shared_pool.toFixed(1)}</span>
                <span>Cohesion: {selected.cohesion.toFixed(2)}</span>
                <span>Stability: {selected.stability.toFixed(2)}</span>
                <span>Rep: {selected.reputation.toFixed(2)}</span>
                <span>Heavy Wins: {selected.heavy_wins}</span>
                <span>Cheaters: {(selected.cheater_ratio * 100).toFixed(0)}%</span>
                {selected.org_structure && <span>Org: {selected.org_structure}</span>}
                {selected.leader_id !== undefined && selected.leader_id !== null && (
                  <span>Leader: #{selected.leader_id}</span>
                )}
              </div>
              <div className="flex flex-wrap gap-1">
                {selected.member_ids.slice(0, 8).map((mid) => (
                  <button
                    key={mid}
                    onClick={() => selectAgent(mid)}
                    className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-sky-300 hover:bg-slate-700"
                  >
                    #{mid}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
