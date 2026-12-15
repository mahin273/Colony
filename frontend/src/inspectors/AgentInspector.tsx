import { useSimulationStore } from "../stores/simulationStore";

export function AgentInspector() {
  const agents = useSimulationStore((s) => s.agents);
  const selectedAgentId = useSimulationStore((s) => s.selectedAgentId);
  const selectAgent = useSimulationStore((s) => s.selectAgent);
  const followAgent = useSimulationStore((s) => s.followAgent);
  const setFollowAgent = useSimulationStore((s) => s.setFollowAgent);
  const agentDetail = useSimulationStore((s) => s.agentDetail);
  const fetchAgentInspection = useSimulationStore((s) => s.fetchAgentInspection);

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-slate-800 bg-slate-900/70 p-3">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Agent Inspector
        </h2>
        <div className="flex items-center gap-1.5">
          <select
            value={selectedAgentId ?? ""}
            onChange={(e) => {
              const val = e.target.value;
              selectAgent(val === "" ? null : Number(val));
            }}
            className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-xs text-slate-200"
          >
            <option value="">Select agent…</option>
            {agents.slice(0, 100).map((a) => (
              <option key={a.id} value={a.id}>
                #{a.id} (G{a.generation})
              </option>
            ))}
          </select>
          {selectedAgentId !== null && (
            <button
              onClick={() => fetchAgentInspection(selectedAgentId)}
              className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-200 hover:bg-slate-700"
            >
              Refresh
            </button>
          )}
        </div>
      </div>

      {!agentDetail ? (
        <p className="text-xs text-slate-500">
          Click an agent sphere in the 3D scene or choose an ID above.
        </p>
      ) : (
        <div className="flex flex-col gap-2.5 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-mono font-semibold text-sky-300">
              Agent #{agentDetail.id} · {agentDetail.action_name}
            </span>
            <label className="flex cursor-pointer items-center gap-1 text-[11px] text-slate-300">
              <input
                type="checkbox"
                checked={followAgent}
                onChange={(e) => setFollowAgent(e.target.checked)}
                className="accent-sky-500"
              />
              Follow
            </label>
          </div>

          <div className="grid grid-cols-2 gap-x-2 gap-y-1 rounded bg-slate-950/60 p-2 font-mono text-[11px] text-slate-300">
            <span>Gen: {agentDetail.generation}</span>
            <span>Lineage: #{agentDetail.root_lineage_id}</span>
            <span>Energy: {agentDetail.energy.toFixed(1)}</span>
            <span>Age: {agentDetail.age}</span>
            <span>Group: {agentDetail.group_id >= 0 ? `G#${agentDetail.group_id}` : "Indep"}</span>
            <span>EMA: {agentDetail.contribution_ema.toFixed(2)}</span>
            <span>Offspring: {agentDetail.offspring_count}</span>
            <span>Life E: {agentDetail.lifetime_energy.toFixed(0)}</span>
          </div>

          {agentDetail.decision_breakdown?.actions && (
            <div className="rounded border border-slate-800 bg-slate-950/50 p-2">
              <div className="mb-1.5 text-[11px] font-semibold text-slate-400">
                Decision Breakdown (Instinct × NN Modulation)
              </div>
              <div className="flex flex-col gap-1 font-mono text-[10px]">
                {agentDetail.decision_breakdown.actions.map((actName, idx) => {
                  const base = agentDetail.decision_breakdown?.base_scores?.[idx] ?? 0;
                  const mod = agentDetail.decision_breakdown?.modulation?.[idx] ?? 0;
                  const fin = agentDetail.decision_breakdown?.final_scores?.[idx] ?? 0;
                  const legal = agentDetail.decision_breakdown?.legality_mask?.[idx] ?? false;
                  const chosen = agentDetail.decision_breakdown?.action === idx;
                  return (
                    <div
                      key={actName}
                      className={`grid grid-cols-4 items-center gap-1 rounded px-1 py-0.5 ${
                        chosen
                          ? "bg-sky-600/30 text-sky-200"
                          : legal
                            ? "text-slate-300"
                            : "text-slate-600"
                      }`}
                    >
                      <span className="truncate">{actName}</span>
                      <span>B:{base.toFixed(2)}</span>
                      <span>M:{mod.toFixed(2)}</span>
                      <span>F:{legal ? fin.toFixed(2) : "mask"}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div className="rounded border border-slate-800 bg-slate-950/50 p-2">
            <div className="mb-1 text-[11px] font-semibold text-slate-400">Genes</div>
            <div className="grid grid-cols-2 gap-1 font-mono text-[10px] text-slate-300">
              {Object.entries(agentDetail.genes).map(([k, v]) => (
                <span key={k} className="truncate">
                  {k}: {v.toFixed(2)}
                </span>
              ))}
            </div>
          </div>

          <div className="rounded border border-slate-800 bg-slate-950/50 p-2 font-mono text-[10px] text-slate-300">
            <div className="mb-1 font-sans text-[11px] font-semibold text-slate-400">
              Memory ({agentDetail.food_memory.length} food, {agentDetail.relationships.length} peers)
            </div>
            {agentDetail.food_memory.slice(0, 2).map((fm, i) => (
              <div key={i} className="truncate text-emerald-300">
                Food ({fm.pos.map((p) => p.toFixed(0)).join(",")}) Q={fm.est_quantity.toFixed(0)}
              </div>
            ))}
            {agentDetail.relationships.slice(0, 3).map((r) => (
              <div key={r.other_id} className="truncate text-slate-300">
                Peer #{r.other_id}: trust={r.trust.toFixed(2)} (n={r.interaction_count})
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
