"""Card E-008 (thread T-013): what removing one of head 10.7's two edges is worth along each seed's path.

The two edges: 10.7 -> logits (138, 444), head 10.7's output line, and 9.9 -> 10.7 query
(127, 377), name mover 9.9's line into head 10.7's query. Seed 0 cut the output at swap 7 and the
input at swap 9; seed 1 cut the output at swap 3 and kept the input; seed 2 cut the input at swap 6.

For seed s, edge e and S_j the circuit after j accepted swaps (S_0 the start, shared by all seeds):
  gain(j) = mean over prompts of [loss_p(S_j) - loss_p(S_j - {e})]
positive when removing e would improve the circuit, with a paired standard error over the 1,000
training prompts. Measured at every j from 0 while e is in S_j up to j = dense, every `every`-th j
after that, and the last j where e is present.

Series (written in Test 14 before any of these were scored):
  A: seed 2, 10.7 -> logits, along the whole path (the prediction under test)
  B: seed 1, 9.9 -> 10.7 query, along the whole path (the mirror)
  C: seed 0, both edges, before each was cut; seed 1 output and seed 2 input before their cuts

Reads results/run_seed{0,1,2}.json; writes results/edge_along_path.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from aes import Objective  # noqa: E402
from fast_eval import FastScorer  # noqa: E402
from setup_model import load_data, load_model, new_graph  # noqa: E402

RESULTS = Path("results")
OUT_EDGE, IN_EDGE = (138, 444), (127, 377)
NAMES = {OUT_EDGE: "10.7 -> logits", IN_EDGE: "9.9 -> 10.7 query"}


def path_of(run):
    path = [frozenset(map(tuple, run["start_edges"]))]
    for acc in run["accepted"]:
        path.append((path[-1] - set(map(tuple, acc["removed"]))) | set(map(tuple, acc["added"])))
    return path


def points(path, e, dense, every):
    present = [j for j, S in enumerate(path) if e in S]
    if not present:
        return []
    last = present[-1]
    js = {j for j in present if j <= dense or j % every == 0} | {last}
    return sorted(js)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", type=int, default=30)
    ap.add_argument("--every", type=int, default=5)
    args = ap.parse_args()

    runs = {s: json.loads((RESULTS / f"run_seed{s}.json").read_text()) for s in (0, 1, 2)}
    paths = {s: path_of(r) for s, r in runs.items()}
    series = [("A", 2, OUT_EDGE), ("B", 1, IN_EDGE), ("C", 0, OUT_EDGE), ("C", 0, IN_EDGE),
              ("C", 1, OUT_EDGE), ("C", 2, IN_EDGE)]

    model = load_model(dev="cpu")
    _, loader = load_data(model, "train", 1000, 100)
    t0 = time.time()
    train = FastScorer(model, loader, device="cpu")
    objective = Objective(train, lambda: new_graph(model), train.full_diffs())
    print(f"cached training prompts in {time.time() - t0:.0f}s", flush=True)

    out = []
    t0 = time.time()
    for label, s, e in series:
        path, run = paths[s], runs[s]
        cut = next((k for k, acc in enumerate(run["accepted"], 1) if list(e) in acc["removed"]), None)
        rows = []
        for j in points(path, e, args.dense, args.every):
            base = objective.per_prompt_loss(path[j])
            paired = base - objective.per_prompt_loss(path[j] - {e})
            logged = run["start_loss"] if j == 0 else run["accepted"][j - 1]["loss_after"]
            rows.append({"j": j, "gain": paired.mean().item(),
                         "se": (paired.std(unbiased=True) / math.sqrt(len(paired))).item(),
                         "rebuild_gap": abs(base.mean().item() - logged)})
        steps = [{"from": a["j"], "to": b["j"], "drop": a["gain"] - b["gain"]} for a, b in zip(rows, rows[1:])]
        big = max(steps, key=lambda x: x["drop"]) if steps else None
        fall = rows[0]["gain"] - rows[-1]["gain"] if rows else 0.0
        out.append({"series": label, "seed": s, "edge": list(e), "name": NAMES[e], "cut_at_swap": cut,
                    "in_final": list(e) in run["final_edges"], "rows": rows, "fall": fall,
                    "largest_step": big, "largest_step_share": (big["drop"] / fall) if big and fall > 0 else None})
        last = rows[-1] if rows else None
        print(f"{label} seed {s} {NAMES[e]:18s} cut at {cut}: {len(rows)} points, gain "
              f"{rows[0]['gain']:+.4f} -> {last['gain']:+.4f} (j={last['j']}); largest step "
              f"{big['from'] if big else '-'}->{big['to'] if big else '-'} "
              f"[{time.time() - t0:.0f}s, {objective.evaluations} scored]", flush=True)

    def series_of(label, s, e):
        return next(x for x in out if x["series"] == label and x["seed"] == s and tuple(x["edge"]) == e)

    def after(x, j0):
        return [r for r in x["rows"] if r["j"] >= j0]

    A, B = series_of("A", 2, OUT_EDGE), series_of("B", 1, IN_EDGE)
    cut2 = series_of("C", 2, IN_EDGE)["cut_at_swap"]      # seed 2's input cut (expected 6)
    cut1 = series_of("C", 1, OUT_EDGE)["cut_at_swap"]      # seed 1's output cut (expected 3)
    a_after, b_after = after(A, cut2), after(B, cut1)
    p1 = bool(A["largest_step"] and A["largest_step"]["to"] == cut2 and A["largest_step_share"] is not None
              and A["largest_step_share"] >= 0.5 and a_after and max(r["gain"] for r in a_after) <= 0.10)
    p2 = bool(B["largest_step"] and B["largest_step"]["to"] == cut1 and B["largest_step_share"] is not None
              and B["largest_step_share"] >= 0.5 and b_after and max(r["gain"] for r in b_after) <= 0.10)
    a_max_after = max((r["gain"] for r in a_after), default=None)
    branch = ("claim: one cut made the other edge cheap, from whichever end came first" if p1 and p2 else
              "missed: seed 2 left a large gain on 10.7 -> logits untaken" if a_max_after is not None and a_max_after >= 0.5 else
              "neither: report the series")
    summary = {"prediction_1_seed2_output": p1, "prediction_2_seed1_input": p2,
               "seed2_input_cut": cut2, "seed1_output_cut": cut1,
               "A_gain_at_start": A["rows"][0]["gain"], "A_gain_before_cut": next((r["gain"] for r in A["rows"] if r["j"] == cut2 - 1), None),
               "A_max_gain_after_cut": a_max_after, "A_in_final": A["in_final"],
               "B_gain_at_start": B["rows"][0]["gain"], "B_max_gain_after_cut": max((r["gain"] for r in b_after), default=None),
               "B_in_final": B["in_final"], "branch": branch,
               "max_rebuild_gap": max(r["rebuild_gap"] for x in out for r in x["rows"]),
               "evaluations": objective.evaluations, "cache_hits": objective.hits, "seconds": time.time() - t0}
    (RESULTS / "edge_along_path.json").write_text(json.dumps({"card": "E-008", "summary": summary, "series": out}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
