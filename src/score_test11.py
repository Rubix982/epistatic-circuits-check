"""Scores Test 11 in EXPECTATIONS.md (thread T-010) on every seed: are the early deletions negative-score edges?

  1. The edge from head 10.7 to the logits is deleted within the first 25 accepted swaps, and is not in the final
     circuit.
  2. Among the first 25 accepted swaps, of the deletion-driven ones that gained at least 0.001, at least two thirds of
     their summed removal effect comes from swaps whose removed edges all have negative scores.
  3. Removals carry at least two thirds of the gain of the first 25 swaps.

Reads results/run_seed{s}.json, split_all_swaps_seed{s}.json and deleted_edge_signs_seed{s}.json for each seed that
has them; writes results/test11.json. (Until 2026-12-30 this was an inline script; the outcomes in EXPECTATIONS.md
were read from it.)
"""
from __future__ import annotations

import json
from pathlib import Path

R = Path("results")
EDGE_107_LOGITS = (138, 444)


def score(s: int) -> dict:
    run = json.loads((R / f"run_seed{s}.json").read_text())
    rows = json.loads((R / f"split_all_swaps_seed{s}.json").read_text())["rows"]
    deleted = json.loads((R / f"deleted_edge_signs_seed{s}.json").read_text())["deleted"]
    removed_at = next((k for k, acc in enumerate(run["accepted"], 1) if list(EDGE_107_LOGITS) in acc["removed"]), None)
    in_final = list(EDGE_107_LOGITS) in run["final_edges"]
    negative = {}
    for d in deleted:
        negative.setdefault(d["k"], []).append(d["score"] < 0)
    first = [r for r in rows if r["k"] <= 25]
    driven = [r for r in first if r["deletion_driven"] and r["gain"] >= 0.001]
    removal = sum(r["removal"] for r in driven)
    all_negative = sum(r["removal"] for r in driven if negative.get(r["k"]) and all(negative[r["k"]]))
    gain25, removal25 = sum(r["gain"] for r in first), sum(r["removal"] for r in first)
    p2, p3 = all_negative / removal, removal25 / gain25
    return {
        "seed": s,
        "p1": {"removed_at_swap": removed_at, "in_final": in_final,
               "holds": removed_at is not None and removed_at <= 25 and not in_final},
        "p2": {"swaps": len(driven), "removal_sum": removal, "all_negative_share": p2, "holds": p2 >= 2 / 3},
        "p3": {"gain_first_25": gain25, "removal_first_25": removal25, "removal_share": p3, "holds": p3 >= 2 / 3},
    }


def main() -> None:
    seeds = [s for s in (0, 1, 2) if all((R / f).exists() for f in
             (f"run_seed{s}.json", f"split_all_swaps_seed{s}.json", f"deleted_edge_signs_seed{s}.json"))]
    out = {"test": "EXPECTATIONS.md, Test 11", "seeds": [score(s) for s in seeds]}
    (R / "test11.json").write_text(json.dumps(out, indent=1))
    for x in out["seeds"]:
        print(f"seed {x['seed']}: 1 {'holds' if x['p1']['holds'] else 'fails'} (removed at swap {x['p1']['removed_at_swap']}, "
              f"in final: {x['p1']['in_final']}); 2 {x['p2']['all_negative_share']:.0%} of {x['p2']['removal_sum']:.3f}; "
              f"3 {x['p3']['removal_share']:.0%} ({x['p3']['removal_first_25']:.3f} of {x['p3']['gain_first_25']:.3f})")


if __name__ == "__main__":
    main()
