from __future__ import annotations

from typing import Any


class HighlightDetector:
    """Rule-based detector that bookmarks notable real state changes (never fabricated)."""

    def __init__(self) -> None:
        self.max_group_size_seen: int = 3
        self.peak_population: int = 0
        self.crash_reported_for_peak: bool = False
        self.max_generation_seen: int = 0
        self.lineages_with_heavy_win: set[int] = set()

    def evaluate(
        self,
        tick: int,
        metrics: dict[str, Any],
        groups: list[dict[str, Any]],
        tick_events: list[dict[str, Any]],
        agent_lineages: dict[int, int],
    ) -> list[dict[str, Any]]:
        highlights: list[dict[str, Any]] = []
        alive = int(metrics.get("alive_count", 0))

        if alive > self.peak_population:
            self.peak_population = alive
            self.crash_reported_for_peak = False
        elif (
            self.peak_population >= 20
            and not self.crash_reported_for_peak
            and alive <= int(self.peak_population * 0.72)
        ):
            self.crash_reported_for_peak = True
            highlights.append(
                {
                    "tick": tick,
                    "kind": "population_crash",
                    "title": f"Population drop ({self.peak_population} -> {alive})",
                    "metadata": {"peak": self.peak_population, "current": alive},
                }
            )

        max_gen = int(metrics.get("max_generation", 0))
        if max_gen > self.max_generation_seen and max_gen >= 2:
            self.max_generation_seen = max_gen
            highlights.append(
                {
                    "tick": tick,
                    "kind": "generation_milestone",
                    "title": f"Reached generation {max_gen}",
                    "metadata": {"generation": max_gen},
                }
            )

        for grp in groups:
            size = int(grp.get("member_count", 0))
            if size > self.max_group_size_seen:
                self.max_group_size_seen = size
                highlights.append(
                    {
                        "tick": tick,
                        "kind": "largest_group",
                        "title": f"Record group G#{grp['id']} ({size} members)",
                        "metadata": {"group_id": grp["id"], "size": size},
                    }
                )

        for evt in tick_events:
            etype = evt.get("event_type")
            meta = evt.get("metadata", {})
            if etype == "heavy_node_claimed":
                for pid in meta.get("participant_ids", []):
                    lin = agent_lineages.get(int(pid))
                    if lin is not None and lin not in self.lineages_with_heavy_win:
                        self.lineages_with_heavy_win.add(lin)
                        highlights.append(
                            {
                                "tick": tick,
                                "kind": "first_heavy_win_lineage",
                                "title": f"First heavy-node win by lineage #{lin}",
                                "metadata": {"lineage_id": lin, "node_id": meta.get("node_id")},
                            }
                        )
                        break
            elif etype == "group_dissolved" and meta.get("had_heavy_win"):
                highlights.append(
                    {
                        "tick": tick,
                        "kind": "group_collapse",
                        "title": f"Notable group G#{meta.get('group_id')} collapsed",
                        "metadata": meta,
                    }
                )

        return highlights
