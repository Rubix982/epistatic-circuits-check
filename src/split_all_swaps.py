"""Card E-003: for every accepted swap, how much of its gain came from the removal and how much
from the addition, in the circuit where the search kept it.

For the k-th accepted swap, with S = S_{k-1} rebuilt by replaying the run:
  gain     = loss(S) - loss(swap(S))          (logged by the run)
  removal  = loss(S) - loss(S - removed)
  addition = loss(S) - loss(S | added)        (B + |added| edges: a measurement, not a candidate)
Loss is a function of the pruned edge set, so a part that leaves the active edges unchanged has
an effect of exactly zero and is not scored. loss(S) is the run's logged value, which E-002
showed the rebuild reproduces exactly; it is re-checked here every 25 swaps.

Reads results/run_seed{seed}.json, writes results/split_all_swaps_seed{seed}.json.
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
    args = ap.parse_args()
    run = json.loads((RESULTS / f"run_seed{args.seed}.json").read_text())

    model = load_model(dev="cpu")
    _, loader = load_data(model, "train", 1000, 100)
    t0 = time.time()
    train = FastScorer(model, loader, device="cpu")
    objective = Objective(train, lambda: new_graph(model), train.full_diffs())
    print(f"cached training prompts in {time.time() - t0:.0f}s", flush=True)

    def part_effect(S_key, base_loss, S_new):
        key = objective.pruned(S_new)[1]
        if key == S_key:
            return 0.0, False
        return base_loss - objective.loss(S_new), True

    S = frozenset(map(tuple, run["start_edges"]))
    out, checks = [], []
    t0 = time.time()
    for k, acc in enumerate(run["accepted"], start=1):
        removed, added = set(map(tuple, acc["removed"])), set(map(tuple, acc["added"]))
        base = acc["loss_before"]
        if k % 25 == 1:
            rebuilt = objective.loss(S)
            checks.append({"k": k, "rebuilt": rebuilt, "logged": base})
        S_key = objective.pruned(S)[1]
        rem, rem_scored = part_effect(S_key, base, S - removed)
        add, add_scored = part_effect(S_key, base, S | added)
        gain = base - acc["loss_after"]
        out.append({
            "k": k, "generation": acc["generation"], "n_removed": len(removed), "n_added": len(added),
            "gain": gain, "removal": rem, "addition": add, "interaction": gain - rem - add,
            "removed_active": len(removed & S_key), "removal_changes_active": rem_scored,
            "addition_changes_active": add_scored,
            "deletion_driven": rem >= gain / 2, "addition_driven": add >= gain / 2,
        })
        if k % 10 == 0 or k == len(run["accepted"]):
            print(f"k={k:3d} gain {gain:+.4f} = removal {rem:+.4f} + addition {add:+.4f} | "
                  f"running removal share {sum(x['removal'] for x in out) / sum(x['gain'] for x in out):.3f} "
                  f"({time.time() - t0:.0f}s, {objective.evaluations} scored)", flush=True)
        S = (S - removed) | added

    G = sum(x["gain"] for x in out)
    R = sum(x["removal"] for x in out)
    A = sum(x["addition"] for x in out)
    share = R / G
    branch = ("deletion: removals carry at least two thirds of the gain" if share >= 2 / 3 else
              "additions: removals carry a third or less" if share <= 1 / 3 else
              "neither: report the split")
    early = [x for x in out if x["k"] <= 50]
    late = [x for x in out if x["k"] > 50]
    summary = {
        "swaps": len(out),
        "total_gain": G, "removal_sum": R, "addition_sum": A, "interaction_sum": G - R - A,
        "removal_share": share, "addition_share": A / G,
        "deletion_driven": sum(x["deletion_driven"] for x in out),
        "addition_driven": sum(x["addition_driven"] for x in out),
        "both": sum(x["deletion_driven"] and x["addition_driven"] for x in out),
        "removal_changes_active": sum(x["removal_changes_active"] for x in out),
        "addition_changes_active": sum(x["addition_changes_active"] for x in out),
        "removal_share_first_50": sum(x["removal"] for x in early) / sum(x["gain"] for x in early),
        "removal_share_after_50": sum(x["removal"] for x in late) / sum(x["gain"] for x in late),
        "rebuild_checks": checks,
        "max_rebuild_gap": max(abs(c["rebuilt"] - c["logged"]) for c in checks),
        "evaluations": objective.evaluations, "cache_hits": objective.hits,
        "seconds": time.time() - t0,
        "branch": branch,
    }
    path = RESULTS / f"split_all_swaps_seed{args.seed}.json"
    path.write_text(json.dumps({"card": "E-003", "summary": summary, "rows": out}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
