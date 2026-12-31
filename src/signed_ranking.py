"""Card E-010 (thread T-015): measured once at the start, does what a swap does to each prompt
predict its gain where it was kept?

E-009 split the 81 strict reversals' swing into a loss part and a model part. This asks the
ranking question on all 197 replayable swaps. With S0 the start, K the circuit a swap was kept
on, e0 and ek its per-prompt effects on the logit difference there, and g(X, e) its gain on X
(loss_or_model.gain), three Spearman correlations across swaps:

    A  g(S0, e0)       against g(K, ek)   the paper's statistic: gain at the start vs where kept
    B  mean(e0)        against mean(ek)   the signed change in logit difference, both places
    C  g(K, e0)        against g(K, ek)   rank once on the per-prompt effect, score at K

C uses K's own logit differences, which one scoring of the current circuit gives, and the
start's per-prompt effect, which is the part a ranking computed once would carry forward.

The rule in Test 16 reads C on the swaps 60 or more in (d = k - 1 >= 60), pooled over seeds.
Reads results/run_seed{0,1,2}.json; writes results/signed_ranking.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from loss_or_model import gain, path_of  # noqa: E402
from run_card import bootstrap_spearman  # noqa: E402

RESULTS = Path("results")
LATE = 60


def objective_for(stub: bool):
    if stub:
        import torch
        g = torch.Generator().manual_seed(0)
        T = torch.randn(1000, generator=g) + 4

        class Stub:
            evaluations = 0
            memo: dict = {}
            target = T

            def diffs(self, S):
                key = frozenset(S)
                if key not in self.memo:
                    self.memo[key] = T - 2 + torch.randn(1000, generator=g) * 0.1
                    self.evaluations += 1
                return self.memo[key]
        return Stub()
    from aes import Objective
    from fast_eval import FastScorer
    from setup_model import load_data, load_model, new_graph
    model = load_model(dev="cpu")
    _, loader = load_data(model, "train", 1000, 100)
    t0 = time.time()
    train = FastScorer(model, loader, device="cpu")
    objective = Objective(train, lambda: new_graph(model), train.full_diffs())
    print(f"cached training prompts in {time.time() - t0:.0f}s", flush=True)
    return objective


def correlations(rows):
    out = {"n": len(rows)}
    for name, x, y in (("A", "g_start", "g_kept"), ("B", "effect_mean_start", "effect_mean_kept"),
                       ("C", "g_start_effect_at_kept", "g_kept")):
        rho, lo, hi = bootstrap_spearman([r[x] for r in rows], [r[y] for r in rows])
        out[name] = {"rho": rho, "ci_low": lo, "ci_high": hi}
    out["C_sign_agrees"] = sum((r["g_start_effect_at_kept"] > 0) == (r["g_kept"] > 0) for r in rows)
    out["A_sign_agrees"] = sum((r["g_start"] > 0) == (r["g_kept"] > 0) for r in rows)
    return out


def main(stub: bool = False) -> int:
    runs = {s: json.loads((RESULTS / f"run_seed{s}.json").read_text()) for s in (0, 1, 2)}
    objective = objective_for(stub)
    T = objective.target
    t0 = time.time()
    out = []
    for s, run in runs.items():
        path = path_of(run)
        S0 = path[0]
        D0 = objective.diffs(S0)
        for row in run["replay"]["rows"]:
            if not row["replayable"]:
                continue
            k = row["k"]
            acc = run["accepted"][k - 1]
            removed, added = set(map(tuple, acc["removed"])), set(map(tuple, acc["added"]))
            DK, DKn = objective.diffs(path[k - 1]), objective.diffs(path[k])
            e0 = objective.diffs((S0 - removed) | added) - D0
            ek = DKn - DK
            out.append({
                "seed": s, "k": k, "d": row["d"], "strict_reversal": bool(row.get("strict_reversal")),
                "n_removed": len(removed), "n_added": len(added),
                "g_start": gain(D0, T, e0), "g_kept": gain(DK, T, ek),
                "g_start_effect_at_kept": gain(DK, T, e0),
                "effect_mean_start": e0.mean().item(), "effect_mean_kept": ek.mean().item(),
                "effect_corr": float(((e0 - e0.mean()) * (ek - ek.mean())).mean()
                                     / (e0.std(unbiased=False) * ek.std(unbiased=False) + 1e-12)),
                "check_start": abs(gain(D0, T, e0) - row["warm_start_effect"]),
                "check_kept": abs(gain(DK, T, ek) - row["accepted_effect"]),
            })
            r = out[-1]
            print(f"seed {s} k={k:3d} A {r['g_start']:+.4f}  kept {r['g_kept']:+.4f}  C {r['g_start_effect_at_kept']:+.4f}"
                  f"  dD {r['effect_mean_start']:+.3f} -> {r['effect_mean_kept']:+.3f}"
                  f"  [{time.time() - t0:.0f}s, {objective.evaluations} scored]", flush=True)

    groups = {"all": out, "late": [r for r in out if r["d"] >= LATE],
              "early": [r for r in out if r["d"] < LATE],
              **{f"seed{s}_late": [r for r in out if r["seed"] == s and r["d"] >= LATE] for s in (0, 1, 2)}}
    by_group = {name: correlations(rows) for name, rows in groups.items()}
    c = by_group["late"]["C"]["rho"]
    branch = ("holds: a ranking on the per-prompt effect, scored at the current circuit, survives late in the search"
              if c is not None and c >= 0.7 else
              "fails: the per-prompt effects themselves change along the search"
              if c is not None and c <= 0.4 else
              "in between: report A, B and C with their intervals")
    summary = {"swaps": len(out), "by_group": by_group, "branch": branch,
               "max_check_start": max((r["check_start"] for r in out), default=None),
               "max_check_kept": max((r["check_kept"] for r in out), default=None),
               "evaluations": objective.evaluations, "seconds": time.time() - t0}
    if not stub:
        (RESULTS / "signed_ranking.json").write_text(json.dumps(
            {"card": "E-010", "summary": summary, "rows": out}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(stub="--stub" in sys.argv))
