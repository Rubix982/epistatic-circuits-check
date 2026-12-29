"""Card E-009 (thread T-014): is each strict reversal in the swap's effect on the logit
difference, or in the loss?

The loss of a circuit S is the mean over prompts of |D_p(S) - T_p|, where D_p(S) is the
circuit's logit difference on prompt p and T_p the full model's. A swap changes each prompt's
logit difference by some amount; call that its effect, e_p. Its gain on a circuit X is

    g(X, e) = mean_p |D_p(X) - T_p|  -  mean_p |D_p(X) + e_p - T_p|

For a strict reversal accepted at swap k, with S0 the start and K = S_{k-1} the circuit it was
accepted on, let e0 be its effect on S0 and ek its effect on K. Then g(S0, e0) is the replay's
warm-start effect (below -2 SE) and g(K, ek) the gain it was accepted for (above 0). The swing
g(K, ek) - g(S0, e0) splits two ways:

    loss part  = g(K, e0) - g(S0, e0)   the start's own effect, moved to where the swap was kept
    model part = g(K, ek) - g(K, e0)    what changed in the effect itself

The loss part is what the swing would have been if the swap did the same thing to every prompt's
logit difference in both places. The order is a choice; the other order and the average of both
(a Shapley split) are reported too. The rule in Test 15 uses the first order, as written above.

Also reported, for every circuit scored: the mean of D_p - T_p and the share of prompts on which
the circuit's logit difference is above the full model's.

Reads results/run_seed{0,1,2}.json; writes results/loss_or_model.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from aes import Objective  # noqa: E402
from fast_eval import FastScorer  # noqa: E402
from setup_model import load_data, load_model, new_graph  # noqa: E402

RESULTS = Path("results")


def path_of(run):
    path = [frozenset(map(tuple, run["start_edges"]))]
    for acc in run["accepted"]:
        path.append((path[-1] - set(map(tuple, acc["removed"]))) | set(map(tuple, acc["added"])))
    return path


def gain(D, T, e):
    return ((D - T).abs().mean() - (D + e - T).abs().mean()).item()


def position(D, T):
    return {"mean_gap": (D - T).mean().item(), "share_above": (D > T).float().mean().item()}


def main(stub: bool = False) -> int:
    runs = {s: json.loads((RESULTS / f"run_seed{s}.json").read_text()) for s in (0, 1, 2)}
    if stub:
        import torch
        g = torch.Generator().manual_seed(0)
        T = torch.randn(1000, generator=g) + 4
        memo = {}

        class Stub:
            evaluations = hits = 0

            def diffs(self, S):
                key = frozenset(S)
                if key not in memo:
                    memo[key] = T - 2 + torch.randn(1000, generator=g) * 0.1
                    self.evaluations += 1
                return memo[key]
        objective = Stub()
    else:
        model = load_model(dev="cpu")
        _, loader = load_data(model, "train", 1000, 100)
        t0 = time.time()
        train = FastScorer(model, loader, device="cpu")
        objective = Objective(train, lambda: new_graph(model), train.full_diffs())
        T = objective.target
        print(f"cached training prompts in {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    out, positions = [], {}
    for s, run in runs.items():
        path = path_of(run)
        S0 = path[0]
        D0 = objective.diffs(S0)
        positions.setdefault(s, {})[0] = position(D0, T)
        kinds = {}
        sp = RESULTS / f"split_reversals_seed{s}.json"
        if sp.exists():
            for r in json.loads(sp.read_text())["rows"]:
                kinds[r["k"]] = ("removal_driven" if r["removal_driven"] else
                                 "addition_driven" if r["addition_driven"] else "neither")
        for row in run["replay"]["rows"]:
            if not row.get("strict_reversal"):
                continue
            k = row["k"]
            acc = run["accepted"][k - 1]
            removed, added = set(map(tuple, acc["removed"])), set(map(tuple, acc["added"]))
            K, Kn = path[k - 1], path[k]
            DK, DKn = objective.diffs(K), objective.diffs(Kn)
            DM0 = objective.diffs((S0 - removed) | added)
            e0, ek = DM0 - D0, DKn - DK
            g_s0_e0, g_k_ek = gain(D0, T, e0), gain(DK, T, ek)
            g_k_e0, g_s0_ek = gain(DK, T, e0), gain(D0, T, ek)
            swing = g_k_ek - g_s0_e0
            loss_part = g_k_e0 - g_s0_e0
            other_order_loss = g_k_ek - g_s0_ek
            positions[s][k - 1] = position(DK, T)
            out.append({
                "seed": s, "k": k, "driver": kinds.get(k), "n_removed": len(removed), "n_added": len(added),
                "g_start": g_s0_e0, "g_kept": g_k_ek, "g_start_effect_at_kept": g_k_e0,
                "g_kept_effect_at_start": g_s0_ek, "swing": swing,
                "loss_part": loss_part, "model_part": swing - loss_part,
                "loss_part_other_order": other_order_loss,
                "loss_part_shapley": 0.5 * (loss_part + other_order_loss),
                "effect_mean_start": e0.mean().item(), "effect_mean_kept": ek.mean().item(),
                "effect_corr": float(((e0 - e0.mean()) * (ek - ek.mean())).mean()
                                     / (e0.std(unbiased=False) * ek.std(unbiased=False) + 1e-12)),
                "check_start": abs(g_s0_e0 - row["warm_start_effect"]),
                "check_kept": abs(g_k_ek - row["accepted_effect"]),
            })
            r = out[-1]
            print(f"seed {s} k={k:3d} start {r['g_start']:+.3f} kept {r['g_kept']:+.3f} "
                  f"start-effect-at-kept {r['g_start_effect_at_kept']:+.3f} loss part "
                  f"{r['loss_part'] / swing if swing else float('nan'):.2f}  dD {r['effect_mean_start']:+.3f} -> "
                  f"{r['effect_mean_kept']:+.3f} [{time.time() - t0:.0f}s, {objective.evaluations} scored]", flush=True)
        for j in (6, 7, 2, 3, 5, len(path) - 1):
            if j < len(path) and j not in positions[s]:
                positions[s][j] = position(objective.diffs(path[j]), T)

    def share(rows, key="loss_part"):
        sw = sum(r["swing"] for r in rows)
        return (sum(r[key] for r in rows) / sw) if sw else None

    groups = {"all": out, **{f"seed{s}": [r for r in out if r["seed"] == s] for s in (0, 1, 2)},
              "removal_driven": [r for r in out if r["driver"] and "removal" in r["driver"]],
              "addition_driven": [r for r in out if r["driver"] and "addition" in r["driver"]]}
    by_group = {name: {"n": len(rows), "swing": sum(r["swing"] for r in rows),
                       "loss_share": share(rows), "loss_share_other_order": share(rows, "loss_part_other_order"),
                       "loss_share_shapley": share(rows, "loss_part_shapley"),
                       "still_reversed_with_start_effect": sum(r["g_start_effect_at_kept"] > 0 for r in rows)}
                for name, rows in groups.items()}
    pooled = by_group["all"]["loss_share"]
    branch = ("loss: most of the reversal comes from where the circuit sits, not from what the swap does"
              if pooled is not None and pooled >= 2 / 3 else
              "model: most of the reversal comes from a change in what the swap does to the logit difference"
              if pooled is not None and pooled <= 1 / 3 else
              "in between: report both parts")
    summary = {"reversals": len(out), "by_group": by_group, "branch": branch,
               "max_check_start": max((r["check_start"] for r in out), default=None),
               "max_check_kept": max((r["check_kept"] for r in out), default=None),
               "evaluations": objective.evaluations, "seconds": time.time() - t0}
    if not stub:
        (RESULTS / "loss_or_model.json").write_text(json.dumps(
            {"card": "E-009", "summary": summary, "positions": positions, "rows": out}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    print(json.dumps(positions, indent=1)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(stub="--stub" in sys.argv))
