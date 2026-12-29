"""Split the replayed swaps by whether they change the active circuit the same way in both places.

A replayed swap m is compared in two circuits: the warm start S0 and the circuit S_{k-1} where the
search accepted it. Pruning (MIB's procedure) drops edges that lie on no input-to-logits path, so
the same swap can change the *active* edge set differently in the two circuits: an added edge may
have no path to sit on in S0, a removed edge may cut a path in one circuit and not the other, and
either may revive or strand other edges.

"same wiring": the active edges the swap adds and removes are identical in S0 and in S_{k-1}.
Any difference in its effect then comes from how the rest of the circuit computes, not from
which edges are connected. "different wiring": everything else.

No forward passes: only pruning. Reads results/run_seed{seed}.json, writes
results/reversal_wiring_seed{seed}.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from aes import Objective
from setup_model import load_model, new_graph

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = json.loads((RESULTS / f"run_seed{args.seed}.json").read_text())
    model = load_model(dev="cpu")
    pruner = Objective(None, lambda: new_graph(model), None)

    def active(S):
        return pruner.pruned(frozenset(S))[1]

    S0 = frozenset(map(tuple, run["start_edges"]))
    A0 = active(S0)
    rows = {r["k"]: r for r in run["replay"]["rows"]}
    S = S0
    out = []
    for k, acc in enumerate(run["accepted"], start=1):
        removed, added = set(map(tuple, acc["removed"])), set(map(tuple, acc["added"]))
        r = rows[k]
        if r["replayable"]:
            Ac = active(S)
            A0m, Acm = active((S0 - removed) | added), active((S - removed) | added)
            gained0, lost0 = A0m - A0, A0 - A0m
            gainedc, lostc = Acm - Ac, Ac - Acm
            out.append({
                "k": k, "d": r["d"], "kind": r["kind"], "strict_reversal": r["strict_reversal"],
                "accepted_effect": r["accepted_effect"], "warm_start_effect": r["warm_start_effect"],
                "se": r["se"],
                "same_wiring": gained0 == gainedc and lost0 == lostc,
                "added_active_at_start": len(added & A0m), "added_active_in_context": len(added & Acm),
                "removed_active_at_start": len(removed & A0), "removed_active_in_context": len(removed & Ac),
                "n_added": len(added), "n_removed": len(removed),
                "active_gained_at_start": len(gained0), "active_lost_at_start": len(lost0),
                "active_gained_in_context": len(gainedc), "active_lost_in_context": len(lostc),
            })
        S = (S - removed) | added

    def tab(sel):
        return {"n": len(sel), "strict_reversals": sum(x["strict_reversal"] for x in sel),
                "kinds": dict(Counter(x["kind"] for x in sel))}

    same = [x for x in out if x["same_wiring"]]
    diff = [x for x in out if not x["same_wiring"]]
    rev = [x for x in out if x["strict_reversal"]]
    summary = {
        "replayable": len(out),
        "same_wiring": tab(same),
        "different_wiring": tab(diff),
        "strict_reversals_by_mechanism": {
            "same_wiring": sum(x["same_wiring"] for x in rev),
            "added_edges_all_inactive_at_start": sum(x["added_active_at_start"] == 0 for x in rev),
            "added_edges_all_active_at_start": sum(x["added_active_at_start"] == x["n_added"] for x in rev),
            "removed_edges_active_at_start_but_not_in_context": sum(
                x["removed_active_at_start"] > x["removed_active_in_context"] for x in rev),
        },
        "by_distance_same_wiring": {
            f"{lo}-{hi}": tab([x for x in same if lo <= x["d"] < hi])
            for lo, hi in [(0, 15), (15, 30), (30, 60), (60, 10 ** 9)]
        },
    }
    path = RESULTS / f"reversal_wiring_seed{args.seed}.json"
    path.write_text(json.dumps({"summary": summary, "rows": out}, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
