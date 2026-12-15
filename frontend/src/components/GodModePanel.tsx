import { useSimulationStore } from "../stores/simulationStore";

export function GodModePanel() {
  const worldSize = useSimulationStore((s) => s.worldSize);
  const groups = useSimulationStore((s) => s.groups);
  const selectedGroupId = useSimulationStore((s) => s.selectedGroupId);
  const applyIntervention = useSimulationStore((s) => s.applyIntervention);

  const centerParams = {
    x: worldSize[0] * 0.5,
    y: worldSize[1] * 0.5,
    z: worldSize[2] * 0.35,
  };

  const targetGroupId = selectedGroupId ?? (groups[0]?.id ?? null);

  return (
    <div className="flex flex-col gap-2.5 rounded-lg border border-slate-800 bg-slate-900/70 p-3">
      <h2 className="text-xs font-semibold uppercase tracking-wider text-rose-400">
        God Mode (Logged Interventions)
      </h2>
      <p className="text-[11px] text-slate-400">
        Every intervention mutates authoritative backend state and records a replayable event.
      </p>

      <div className="grid grid-cols-2 gap-2 text-xs">
        <button
          onClick={() => applyIntervention("drop_food", { ...centerParams, quantity: 120 })}
          className="rounded border border-emerald-700/50 bg-emerald-950/40 px-2 py-1.5 text-emerald-200 hover:bg-emerald-900/50"
        >
          Drop Food (Center)
        </button>
        <button
          onClick={() => applyIntervention("trigger_boom", { factor: 1.6 })}
          className="rounded border border-sky-700/50 bg-sky-950/40 px-2 py-1.5 text-sky-200 hover:bg-sky-900/50"
        >
          Resource Boom
        </button>
        <button
          onClick={() => applyIntervention("trigger_famine", { factor: 0.35 })}
          className="rounded border border-amber-700/50 bg-amber-950/40 px-2 py-1.5 text-amber-200 hover:bg-amber-900/50"
        >
          Trigger Famine
        </button>
        <button
          onClick={() => applyIntervention("relocate_resources")}
          className="rounded border border-indigo-700/50 bg-indigo-950/40 px-2 py-1.5 text-indigo-200 hover:bg-indigo-900/50"
        >
          Relocate Food
        </button>
        <button
          onClick={() => applyIntervention("place_obstacle", { ...centerParams, radius: 55 })}
          className="rounded border border-rose-700/50 bg-rose-950/40 px-2 py-1.5 text-rose-200 hover:bg-rose-900/50"
        >
          Place Obstacle
        </button>
        <button
          onClick={() => applyIntervention("clear_obstacles")}
          className="rounded border border-slate-700 bg-slate-800 px-2 py-1.5 text-slate-200 hover:bg-slate-700"
        >
          Clear Obstacles
        </button>
        <button
          onClick={() => applyIntervention("cull_fraction", { fraction: 0.25 })}
          className="rounded border border-rose-700/60 bg-rose-950/60 px-2 py-1.5 text-rose-200 hover:bg-rose-900/70"
        >
          Cull 25% Pop
        </button>
        <button
          disabled={targetGroupId === null}
          onClick={() =>
            targetGroupId !== null && applyIntervention("remove_group", { group_id: targetGroupId })
          }
          className="rounded border border-orange-700/50 bg-orange-950/40 px-2 py-1.5 text-orange-200 hover:bg-orange-900/50 disabled:opacity-40"
        >
          {targetGroupId !== null ? `Dissolve G#${targetGroupId}` : "No Group"}
        </button>
      </div>
    </div>
  );
}
