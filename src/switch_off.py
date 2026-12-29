"""Card E-007: the cost of each reversed deletion along the search's path.

For each removal-driven strict reversal k of the run (from E-002), with R its removed edges and
S_j the circuit after j accepted swaps (S_0 the start):
  cost(j) = loss(S_j - R) - loss(S_j)
measured at j = 0..min(k-1, 30), every fifth j after that, and j = k-1. loss(S_j) is the run's
logged value (E-002 and E-003 showed the rebuild reproduces it exactly); cost(0) and cost(k-1)
are checked against E-002's removal effects.

fall = cost(0) - cost(k-1). The largest step is the biggest drop between consecutive measured
points (one swap up to j = 30, five after). Sharp: the largest step carries at least half the fall.

Reads results/run_seed{seed}.json and results/split_reversals_seed{seed}.json,
writes results/switch_off_seed{seed}.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from aes import Objective  # noqa: E402
from fast_eval import FastScorer  # noqa: E402
from setup_model import load_data, load_model, new_graph  # noqa: E402

RESULTS = Path("results")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dense", type=int, default=30)
    ap.add_argument("--every", type=int, default=5)
    args = ap.parse_args()
    run = json.loads((RESULTS / f"run_seed{args.seed}.json").read_text())
    rev = json.loads((RESULTS / f"split_reversals_seed{args.seed}.json").read_text())["rows"]
    targets = [x for x in rev if x["removal_driven"]]

    path = [frozenset(map(tuple, run["start_edges"]))]
    logged = [run["start_loss"]]
    for acc in run["accepted"]:
        path.append((path[-1] - set(map(tuple, acc["removed"]))) | set(map(tuple, acc["added"])))
        logged.append(acc["loss_after"])

    model = load_model(dev="cpu")
    _, loader = load_data(model, "train", 1000, 100)
    t0 = time.time()
    train = FastScorer(model, loader, device="cpu")
    objective = Objective(train, lambda: new_graph(model), train.full_diffs())
    print(f"cached training prompts in {time.time() - t0:.0f}s; {len(targets)} reversals", flush=True)

    out = []
    t0 = time.time()
    for x in targets:
        k = x["k"]
        R = set(map(tuple, run["accepted"][k - 1]["removed"]))
        js = sorted(set(range(0, min(k - 1, args.dense) + 1))
                    | set(range(args.dense + args.every, k, args.every)) | {k - 1})
        costs = []
        for j in js:
            present = len(R & path[j])
            c = objective.loss(path[j] - R) - logged[j] if present else 0.0
            costs.append({"j": j, "cost": c, "removed_present": present})
        fall = costs[0]["cost"] - costs[-1]["cost"]
        steps = [{"from": a["j"], "to": b["j"], "drop": a["cost"] - b["cost"]} for a, b in zip(costs, costs[1:])]
        big = max(steps, key=lambda s: s["drop"]) if steps else None
        row = {
            "k": k, "removed": [list(e) for e in R], "points": len(js), "costs": costs,
            "fall": fall, "largest_step": big,
            "largest_step_share": (big["drop"] / fall) if big and fall > 0 else None,
            "sharp": bool(big and fall > 0 and big["drop"] >= 0.5 * fall),
            "max_rise": max([-s["drop"] for s in steps] + [0.0]),
            "check_start": {"here": costs[0]["cost"], "e002": -x["start"]["removal"]},
            "check_kept": {"here": costs[-1]["cost"], "e002": -x["kept"]["removal"]},
        }
        out.append(row)
        print(f"k={k:3d} {len(js):3d} points: cost {costs[0]['cost']:+.4f} -> {costs[-1]['cost']:+.4f}; "
              f"largest step {big['from']}->{big['to']} drops {big['drop']:+.4f} "
              f"({row['largest_step_share'] if row['largest_step_share'] is not None else float('nan'):.2f} of the fall) "
              f"[{time.time() - t0:.0f}s, {objective.evaluations} scored]", flush=True)

    sharp = sum(r["sharp"] for r in out)
    n = len(out)
    branch = ("claim: each deleted edge was switched off by one identifiable earlier change" if sharp >= 2 * n / 3 else
              "gradual: the edges lost their value over many swaps" if sharp <= n / 3 else
              "neither: report the distribution")
    where = {}
    for r in out:
        if r["sharp"]:
            key = f"{r['largest_step']['from']}->{r['largest_step']['to']}"
            where[key] = where.get(key, 0) + 1
    s19 = next((r for r in out if r["k"] == 19), None)
    summary = {
        "reversals": n, "sharp": sharp, "branch": branch,
        "sharp_steps": dict(sorted(where.items(), key=lambda kv: -kv[1])),
        "swap19_largest_step": s19["largest_step"] if s19 else None,
        "swap19_switches_at_7": bool(s19 and s19["largest_step"]["to"] == 7 and s19["largest_step"]["from"] == 6),
        "max_check_gap": max(max(abs(r["check_start"]["here"] - r["check_start"]["e002"]),
                                 abs(r["check_kept"]["here"] - r["check_kept"]["e002"])) for r in out),
        "evaluations": objective.evaluations, "cache_hits": objective.hits,
        "seconds": time.time() - t0,
    }
    (RESULTS / f"switch_off_seed{args.seed}.json").write_text(
        json.dumps({"card": "E-007", "summary": summary, "rows": out}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
