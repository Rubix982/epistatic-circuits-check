"""Card E-001: one AES run on GPT-2 small IOI at the 0.5% budget, then the replay of every
accepted mutation on the starting circuit.

Steps, each written to results/ as it finishes so a stopped run keeps what it has:
1. warm start: the top 162 edges by |EAP-IG-inputs score| (MIB's top-k, unpruned), B = 162
2. the search (Algorithm 1; λ = 5, T = 800, π = 0.7, ρ = 0.5) on the 1,000 training prompts
3. replay: each accepted mutation that can be applied to the warm start, its effect there,
   with a paired standard error over the training prompts; and consecutive pairs replayed
   in the other order
4. held-out faithfulness on MIB's 1,000 test prompts for the warm start and the final circuit

    python src/run_card.py --seed 0 [--generations 800]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from scipy.stats import spearmanr

sys.path.insert(0, "src")
from aes import Objective, Topology, search  # noqa: E402
from eap.graph import Graph  # noqa: E402
from fast_eval import FastScorer  # noqa: E402
from setup_model import load_data, load_model, new_graph  # noqa: E402

RESULTS = Path("results")
BUDGET = 162            # floor(0.005 * 32,491)


def edges_of(matrix) -> frozenset:
    return frozenset(tuple(x) for x in matrix.nonzero().tolist())


def as_lists(edges) -> list:
    return sorted([list(e) for e in edges])


def warm_start(scores_path: Path):
    g = Graph.from_json(str(scores_path))
    g.apply_topn(BUDGET, absolute=True, prune=False)
    return edges_of(g.in_graph), g.scores.clone()


def bootstrap_spearman(x, y, n=2000, seed=0):
    if len(x) < 4:
        return None, None, None
    rho = float(spearmanr(x, y).statistic)
    rng = random.Random(seed)
    idx = list(range(len(x)))
    sims = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        r = float(spearmanr([x[i] for i in s], [y[i] for i in s]).statistic)
        if not math.isnan(r):
            sims.append(r)
    sims.sort()
    if not sims:
        return rho, None, None
    return rho, sims[int(0.025 * len(sims))], sims[int(0.975 * len(sims)) - 1]


def replay(run, objective: Objective) -> dict:
    S0 = run.start
    per0 = objective.per_prompt_loss(S0)
    rows = []
    S = S0
    for k, acc in enumerate(run.accepted, start=1):
        removed, added = set(map(tuple, acc.removed)), set(map(tuple, acc.added))
        accepted_effect = acc.loss_before - acc.loss_after
        row = {"k": k, "d": k - 1, "generation": acc.generation, "accepted_effect": accepted_effect,
               "replayable": removed <= S0 and not (added & S0)}
        if row["replayable"]:
            per_m = objective.per_prompt_loss((S0 - removed) | added)
            paired = per0 - per_m                     # positive: the mutation helps the warm start
            row["warm_start_effect"] = paired.mean().item()
            row["se"] = (paired.std(unbiased=True) / math.sqrt(len(paired))).item()
        rows.append(row)
        S = (S - removed) | added
    rep = [r for r in rows if r["replayable"]]
    n = len(rep)

    def kind(r):
        a, w = r["accepted_effect"], r["warm_start_effect"]
        if w < 0:
            return "sign"
        ratio = w / a if a else float("inf")
        return "close" if 0.5 <= ratio <= 2 else "magnitude"

    for r in rep:
        r["kind"] = kind(r)
        r["strict_reversal"] = r["warm_start_effect"] < -2 * r["se"]
    bins = [(0, 15), (15, 30), (30, 45), (45, 60), (60, 10 ** 9)]
    gamma = []
    for lo, hi in bins:
        sel = [r for r in rep if lo <= r["d"] < hi]
        rho, low, high = bootstrap_spearman([r["warm_start_effect"] for r in sel], [r["accepted_effect"] for r in sel])
        gamma.append({"d_from": lo, "d_to": None if hi == 10 ** 9 else hi, "n": len(sel),
                      "gamma": rho, "ci_low": low, "ci_high": high})

    # consecutive pairs a, b acting on disjoint edges: b applied before a
    pairs = []
    S = S0
    for k in range(len(run.accepted) - 1):
        a, b = run.accepted[k], run.accepted[k + 1]
        a_edges = set(map(tuple, a.removed)) | set(map(tuple, a.added))
        b_edges = set(map(tuple, b.removed)) | set(map(tuple, b.added))
        if not (a_edges & b_edges):
            before = objective.loss(S)
            b_first = (S - set(map(tuple, b.removed))) | set(map(tuple, b.added))
            pairs.append({"k": k + 2, "b_in_context": b.loss_before - b.loss_after,
                          "b_before_a": before - objective.loss(b_first)})
        S = (S - set(map(tuple, a.removed))) | set(map(tuple, a.added))
    pair_rho = bootstrap_spearman([p["b_before_a"] for p in pairs], [p["b_in_context"] for p in pairs])
    return {
        "accepted": len(run.accepted),
        "replayable": n,
        "close": sum(r["kind"] == "close" for r in rep),
        "magnitude": sum(r["kind"] == "magnitude" for r in rep),
        "sign": sum(r["kind"] == "sign" for r in rep),
        "strict_reversals": sum(r["strict_reversal"] for r in rep),
        "strict_reversal_share": (sum(r["strict_reversal"] for r in rep) / n) if n else None,
        "share_of_loss_reduction_replayable": (sum(r["accepted_effect"] for r in rep)
                                               / max(run.start_loss - run.final_loss, 1e-12)),
        "gamma_by_distance": gamma,
        "consecutive_pairs": len(pairs),
        "consecutive_pairs_sign_reversed": sum(p["b_before_a"] < 0 for p in pairs),
        "consecutive_pairs_spearman": {"rho": pair_rho[0], "ci_low": pair_rho[1], "ci_high": pair_rho[2]},
        "rows": rows,
        "pairs": pairs,
    }


def verdict(rep: dict, gate: float, final_faith: float) -> str:
    if final_faith < gate:
        return f"search not reproduced: held-out faithfulness {final_faith:.3f} < {gate}"
    share = rep["strict_reversal_share"]
    late = next((g for g in rep["gamma_by_distance"] if g["d_from"] == 60), None)
    late_gamma = late["gamma"] if late and late["gamma"] is not None else None
    if share is not None and share >= 0.10:
        return "holds: at least 10% of replayable accepted mutations strictly reversed"
    if share is not None and share < 0.03 and late_gamma is not None and late_gamma >= 0.8:
        return "near additive: under 3% strictly reversed and gamma(d >= 60) >= 0.8"
    return "weaker than in Qwen; claim neither (see the numbers)"


def faithfulness(model, S_list, label_names) -> dict:
    data, loader = load_data(model, "test", 1000, 100)
    test = FastScorer(model, loader, device="cpu")
    full = test.full_diffs()
    g = new_graph(model)
    objective = Objective(test, lambda: new_graph(model), full)
    empty = objective.diffs(frozenset())
    out = {"full_mean": full.mean().item(), "empty_mean": empty.mean().item()}
    for name, S in zip(label_names, S_list):
        d = objective.diffs(S)
        out[name] = {"faithfulness": ((d.mean() - empty.mean()) / (full.mean() - empty.mean())).item(),
                     "mae": (d - full).abs().mean().item(),
                     "active_edges": len(objective.pruned(S)[1])}
    del test
    gc.collect()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=800)
    ap.add_argument("--gate", type=float, default=0.85)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"run_seed{args.seed}.json"
    torch.manual_seed(args.seed)

    model = load_model(dev="cpu")
    S0, scores = warm_start(RESULTS / "eap_ig_inputs_gpt2_ioi.json")
    print(f"warm start: {len(S0)} edges (B)")
    data, loader = load_data(model, "train", 1000, 100)
    t = time.time()
    train = FastScorer(model, loader, device="cpu")
    target = train.full_diffs()
    print(f"cached {len(data)} training prompts in {time.time() - t:.0f}s")
    topo = Topology(new_graph(model))
    objective = Objective(train, lambda: new_graph(model), target)

    t = time.time()
    objective.loss(S0)
    print(f"one circuit scored in {time.time() - t:.2f}s")

    def checkpoint(run, generation):
        (RESULTS / f"run_seed{args.seed}.partial.json").write_text(json.dumps({
            "generation": generation, "start_loss": run.start_loss, "loss": run.final_loss,
            "losses": run.losses, "evaluations": objective.evaluations, "cache_hits": objective.hits,
            "accepted": [{"generation": a.generation, "removed": [list(e) for e in a.removed],
                          "added": [list(e) for e in a.added], "loss_before": a.loss_before,
                          "loss_after": a.loss_after} for a in run.accepted],
            "current_edges": as_lists(run.final)}))

    t = time.time()
    run = search(S0, objective, topo, scores, seed=args.seed, generations=args.generations, log_every=25,
                 log=lambda s: print(f"{s} ({time.time() - t:.0f}s)", flush=True), checkpoint=checkpoint)
    result = {"card": "E-001", "seed": args.seed, "model": "gpt2-small", "task": "ioi", "budget_edges": BUDGET,
              "settings": {"generations": args.generations, "children": 5, "pi": 0.7, "rho": 0.5,
                           "train_prompts": len(data)},
              "search_seconds": round(time.time() - t),
              "start_loss": run.start_loss, "final_loss": run.final_loss,
              "evaluations": run.evaluations, "cache_hits": run.cache_hits,
              "losses": run.losses,
              "accepted": [{"generation": a.generation, "removed": [list(e) for e in a.removed],
                            "added": [list(e) for e in a.added], "loss_before": a.loss_before,
                            "loss_after": a.loss_after} for a in run.accepted],
              "start_edges": as_lists(run.start), "final_edges": as_lists(run.final),
              "jaccard_start_final": len(run.start & run.final) / len(run.start | run.final)}
    out_path.write_text(json.dumps(result))
    print(f"search done: loss {run.start_loss:.4f} -> {run.final_loss:.4f}, {len(run.accepted)} accepted")

    t = time.time()
    result["replay"] = replay(run, objective)
    out_path.write_text(json.dumps(result))
    r = result["replay"]
    print(f"replay ({time.time() - t:.0f}s): {r['replayable']} of {r['accepted']} replayable; "
          f"{r['sign']} reverse sign, {r['strict_reversals']} beyond 2 SE ({r['strict_reversal_share']})")

    del train, objective
    gc.collect()
    result["held_out"] = faithfulness(model, [run.start, run.final], ["warm_start", "final"])
    result["verdict"] = verdict(r, args.gate, result["held_out"]["final"]["faithfulness"])
    out_path.write_text(json.dumps(result))
    print("held out:", {k: v for k, v in result["held_out"].items()})
    print("verdict:", result["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
