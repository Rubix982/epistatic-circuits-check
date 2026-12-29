"""Card E-004: the EAP-IG score sign of the edges the search deleted early.

Early-deleted edges: every edge removed by a deletion-driven swap among the first 25 accepted
swaps that gained at least 0.001 (from E-003's split). Compared against all 162 starting edges,
and against the starting edges that were active after pruning. Stored scores only.

Reads results/eap_ig_inputs_gpt2_ioi.json, results/run_seed{seed}.json and
results/split_all_swaps_seed{seed}.json; writes results/deleted_edge_signs_seed{seed}.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from eap.graph import Graph  # noqa: E402

RESULTS = Path("results")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--first", type=int, default=25)
    args = ap.parse_args()
    g = Graph.from_json(str(RESULTS / "eap_ig_inputs_gpt2_ioi.json"))
    scores = g.scores
    run = json.loads((RESULTS / f"run_seed{args.seed}.json").read_text())
    split = json.loads((RESULTS / f"split_all_swaps_seed{args.seed}.json").read_text())["rows"]

    S0 = [tuple(e) for e in run["start_edges"]]
    score = {e: scores[e].item() for e in S0}
    ranked = sorted(S0, key=lambda e: -abs(score[e]))
    rank = {e: i + 1 for i, e in enumerate(ranked)}

    early = [x for x in split if x["k"] <= args.first and x["gain"] >= 1e-3 and x["deletion_driven"]]
    deleted = []
    for x in early:
        acc = run["accepted"][x["k"] - 1]
        for e in map(tuple, acc["removed"]):
            s = scores[e].item()
            deleted.append({"k": x["k"], "edge": list(e), "score": s, "in_start": e in score,
                            "abs_rank_in_start": rank.get(e), "swap_removal_effect": x["removal"],
                            "n_removed_in_swap": len(acc["removed"])})

    def neg_share(vals):
        return sum(v < 0 for v in vals) / len(vals) if vals else None

    single = [d for d in deleted if d["n_removed_in_swap"] == 1]
    gain_neg = sum(d["swap_removal_effect"] for d in single if d["score"] < 0)
    gain_all = sum(d["swap_removal_effect"] for d in single)
    start_share = neg_share(list(score.values()))
    del_share = neg_share([d["score"] for d in deleted])
    if del_share is not None and del_share >= 0.5 and del_share >= 2 * start_share:
        branch = "claim: early deletions are largely negative-score edges"
    elif del_share is not None and del_share <= start_share:
        branch = "withdrawn: early deletions are no more often negative than the start"
    else:
        branch = "neither: report the two shares"
    summary = {
        "first": args.first,
        "early_deletion_swaps": len(early),
        "deleted_edges": len(deleted),
        "deleted_edges_in_start": sum(d["in_start"] for d in deleted),
        "negative_share_deleted": del_share,
        "negative_share_start": start_share,
        "negative_in_start": sum(v < 0 for v in score.values()),
        "abs_ranks_deleted": sorted(d["abs_rank_in_start"] for d in deleted if d["abs_rank_in_start"]),
        "single_edge_swaps": len(single),
        "removal_gain_share_from_negative_single_edges": gain_neg / gain_all if gain_all else None,
        "branch": branch,
    }
    path = RESULTS / f"deleted_edge_signs_seed{args.seed}.json"
    path.write_text(json.dumps({"card": "E-004", "summary": summary, "deleted": deleted}, indent=1))
    print(json.dumps(summary, indent=1))
    for d in deleted:
        print(f"k={d['k']:3d} edge {d['edge']} score {d['score']:+.4f} rank {d['abs_rank_in_start']} "
              f"swap removal {d['swap_removal_effect']:+.4f} ({d['n_removed_in_swap']} removed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
