"""Card E-006: near-start agreement on either side of the largest early change (swap 7 in seed 0).

Rank correlation between each replayable swap's effect on the starting circuit and its effect
where kept, for swaps 1..split and split+1..last. Stored replay rows only.
Reads results/run_seed{seed}.json, writes results/near_start_split_seed{seed}.json.
"""
import argparse
import json
from pathlib import Path

from scipy.stats import spearmanr

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", type=int, default=7)
    ap.add_argument("--last", type=int, default=15)
    args = ap.parse_args()
    r = json.loads((RESULTS / f"run_seed{args.seed}.json").read_text())
    rows = [x for x in r["replay"]["rows"] if x["replayable"]]
    a = r["accepted"]

    def side(lo, hi):
        sel = [x for x in rows if lo <= x["k"] <= hi]
        rho = float(spearmanr([x["warm_start_effect"] for x in sel], [x["accepted_effect"] for x in sel]).statistic)
        return {"swaps": [lo, hi], "n": len(sel), "rho": rho,
                "loss_moved": [r["start_loss"] - a[lo - 1]["loss_before"], r["start_loss"] - a[hi - 1]["loss_before"]],
                "rows": [{"k": x["k"], "at_start": x["warm_start_effect"], "where_kept": x["accepted_effect"]} for x in sel]}

    before, after = side(1, args.split), side(args.split + 1, args.last)
    if before["rho"] >= 0.8 and after["rho"] <= 0.5:
        branch = "claim: low near-start agreement comes from the large early change"
    elif before["rho"] <= 0.5:
        branch = "not the explanation: agreement is low before the large change too"
    else:
        branch = "neither: report both, repeat pooled over seeds"
    out = {"card": "E-006", "seed": args.seed, "before": before, "after": after, "branch": branch}
    (RESULTS / f"near_start_split_seed{args.seed}.json").write_text(json.dumps(out, indent=1))
    for s in (before, after):
        print(f"swaps {s['swaps']}: n={s['n']} rho={s['rho']:.3f} loss moved {s['loss_moved'][0]:.3f}-{s['loss_moved'][1]:.3f}")
        for x in s["rows"]:
            print(f"   k={x['k']:2d} at start {x['at_start']:+.4f}  where kept {x['where_kept']:+.4f}")
    print(branch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
