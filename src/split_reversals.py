"""Card E-002: split each strictly reversed swap into its removal and its addition.

For every accepted swap that strictly reversed on the warm start in E-001, score on the 1,000
training prompts:
  start:  S0 - removed   (removal only)      S0 | added   (addition only)
  kept:   S_{k-1}        (the circuit where the swap was accepted, rebuilt by replaying the run)
          S_{k-1} - removed                  S_{k-1} | added
The "addition only" circuits hold B + |added| edges, one or two over the budget. They are
measurements, not search candidates.

Effects are loss reductions (positive helps), paired over prompts, as in the E-001 replay.
Reads results/run_seed{seed}.json, writes results/split_reversals_seed{seed}.json.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from aes import Objective  # noqa: E402
from fast_eval import FastScorer  # noqa: E402
from setup_model import load_data, load_model, new_graph  # noqa: E402

RESULTS = Path("results")


def effect(base, other):
    paired = base - other                      # positive: the change lowers the loss
    return paired.mean().item(), (paired.std(unbiased=True) / math.sqrt(len(paired))).item()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = json.loads((RESULTS / f"run_seed{args.seed}.json").read_text())
    rows = {r["k"]: r for r in run["replay"]["rows"]}

    model = load_model(dev="cpu")
    _, loader = load_data(model, "train", 1000, 100)
    t = time.time()
    train = FastScorer(model, loader, device="cpu")
    objective = Objective(train, lambda: new_graph(model), train.full_diffs())
    print(f"cached training prompts in {time.time() - t:.0f}s", flush=True)

    S0 = frozenset(map(tuple, run["start_edges"]))
    p0 = objective.per_prompt_loss(S0)
    print(f"start loss {p0.mean().item():.4f} (run: {run['start_loss']:.4f})", flush=True)

    out, S = [], S0
    for k, acc in enumerate(run["accepted"], start=1):
        removed, added = set(map(tuple, acc["removed"])), set(map(tuple, acc["added"]))
        r = rows[k]
        if r["replayable"] and r["strict_reversal"]:
            t = time.time()
            pc = objective.per_prompt_loss(S)
            rem0, se_rem0 = effect(p0, objective.per_prompt_loss(S0 - removed))
            add0, se_add0 = effect(p0, objective.per_prompt_loss(S0 | added))
            remc, se_remc = effect(pc, objective.per_prompt_loss(S - removed))
            addc, se_addc = effect(pc, objective.per_prompt_loss(S | added))
            whole0, wholec = r["warm_start_effect"], r["accepted_effect"]
            cost_rem0, cost_remc = -rem0, -remc
            row = {
                "k": k, "d": r["d"], "n_removed": len(removed), "n_added": len(added),
                "kept_loss_rebuilt": pc.mean().item(), "kept_loss_in_run": acc["loss_before"],
                "start": {"whole": whole0, "whole_se": r["se"], "removal": rem0, "removal_se": se_rem0,
                          "addition": add0, "addition_se": se_add0, "interaction": whole0 - rem0 - add0},
                "kept": {"whole": wholec, "removal": remc, "removal_se": se_remc,
                         "addition": addc, "addition_se": se_addc, "interaction": wholec - remc - addc},
                "removal_driven": rem0 <= 0.5 * whole0,
                "addition_driven": add0 <= 0.5 * whole0,
                "removal_nearly_free_where_kept": cost_rem0 > 0 and cost_remc < 0.1 * cost_rem0,
            }
            out.append(row)
            print(f"k={k:3d} d={r['d']:3d} start: whole {whole0:+.4f} = removal {rem0:+.4f} + addition "
                  f"{add0:+.4f} + {row['start']['interaction']:+.4f} | kept: whole {wholec:+.4f} = removal "
                  f"{remc:+.4f} + addition {addc:+.4f} | rebuilt {pc.mean().item():.4f} vs "
                  f"{acc['loss_before']:.4f} ({time.time() - t:.0f}s)", flush=True)
        S = (S - removed) | added

    n = len(out)
    rd = [x for x in out if x["removal_driven"]]
    free = [x for x in rd if x["removal_nearly_free_where_kept"]]
    if len(rd) >= 24 and len(free) >= 2 * len(rd) / 3:
        branch = "claim: mostly removals the evolved circuit had stopped needing"
    elif len(rd) <= 12:
        branch = "withdrawn: the cost at the start is not mainly in the removed edges"
    else:
        branch = "neither: report the numbers"

    def med(path):
        return st.median(x[path[0]][path[1]] for x in out)

    summary = {
        "reversals": n,
        "removal_driven": len(rd),
        "addition_driven": sum(x["addition_driven"] for x in out),
        "both": sum(x["removal_driven"] and x["addition_driven"] for x in out),
        "removal_driven_and_nearly_free_where_kept": len(free),
        "max_rebuild_gap": max(abs(x["kept_loss_rebuilt"] - x["kept_loss_in_run"]) for x in out),
        "medians": {f"{a}_{b}": med((a, b)) for a in ("start", "kept")
                    for b in ("whole", "removal", "addition", "interaction")},
        "sums": {f"{a}_{b}": sum(x[a][b] for x in out) for a in ("start", "kept")
                 for b in ("whole", "removal", "addition", "interaction")},
        "evaluations": objective.evaluations, "cache_hits": objective.hits,
        "branch": branch,
    }
    path = RESULTS / f"split_reversals_seed{args.seed}.json"
    path.write_text(json.dumps({"card": "E-002", "summary": summary, "rows": out}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
