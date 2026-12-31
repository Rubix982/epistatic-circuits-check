"""Everything the video shows, from the run's own results: writes writeup/video/data.js.

For seed 0, where each of the 1,000 training sentences sits around the full model's answer (the gap D_p(S) - T_p,
the circuit's logit difference minus the full model's; the loss is the mean of |gap|), for these circuits:
  start, start8   the circuit every seed starts from, and the same with swap 8 applied (swap 8 tried on the start)
  s6, s7, s8      before and after swap 7 (it cut head 10.7's line to the output), and after swap 8 where it was kept
Also: the sentence the video follows, chosen by the rule in pick_example(); where each circuit's edges sit among all of
GPT-2 small's edges, for the pin board, and the same edges as a graph (which node each runs from and to) for the 3D
model; and, for all three seeds, which replayable kept swaps made the starting
circuit worse (strict reversals).

Run from the project root (about a minute on CPU): python writeup/video/data.py
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from aes import Objective  # noqa: E402
from fast_eval import FastScorer  # noqa: E402
from setup_model import load_data, load_model, new_graph  # noqa: E402

R = Path("results")
OUT = Path("writeup/video/data.js")


def path_of(run, upto):
    path = [frozenset(map(tuple, run["start_edges"]))]
    for acc in run["accepted"][:upto]:
        path.append((path[-1] - set(map(tuple, acc["removed"]))) | set(map(tuple, acc["added"])))
    return path


def pick_example(g, full):
    """The sentence whose own dot tells the story: short of the full model at the start and pushed further away by swap 8
    there, past the line once swap 7 is in, and brought back toward it by swap 8; and the starting circuit still picks
    the right name on it, so its answer can be drawn as a bar. Of those, the one swap 8 moves furthest, taking the
    smaller of its two moves, so both can be seen. (The first sentence in the file stays short in every circuit, so its
    dot gets worse both times and would argue against the caption; the one swap 8 leaves closest to the line barely
    moves.)"""
    ok = [i for i in range(len(g["start"]))
          if g["start"][i] < -1 and g["start8"][i] < g["start"][i] - 0.15 and g["s6"][i] < 0
          and g["s7"][i] > 0.4 and 0 <= g["s8"][i] < g["s7"][i] - 0.2 and full[i] + g["start"][i] > 0]
    return max(ok, key=lambda i: min(g["start"][i] - g["start8"][i], g["s7"][i] - g["s8"][i]))


def main() -> None:
    run = json.loads((R / "run_seed0.json").read_text())
    path = path_of(run, 8)
    sw8 = run["accepted"][7]
    rem, add = set(map(tuple, sw8["removed"])), set(map(tuple, sw8["added"]))

    model = load_model(dev="cpu")
    dataset, loader = load_data(model, "train", 1000, 100)
    train = FastScorer(model, loader, device="cpu")
    objective = Objective(train, lambda: new_graph(model), train.full_diffs())
    T = objective.target
    circuits = {"start": path[0], "start8": (path[0] - rem) | add, "s6": path[6], "s7": path[7], "s8": path[8]}
    gaps = {k: [round(float(x), 4) for x in objective.diffs(S) - T] for k, S in circuits.items()}
    full = [round(float(x), 4) for x in T]
    ex = pick_example(gaps, full)
    rows = dataset.dataset if hasattr(dataset, "dataset") else dataset
    row = dict(rows[ex])
    choices = ast.literal_eval(row["choices"]) if isinstance(row["choices"], str) else row["choices"]

    graph = new_graph(model)
    # every edge as (forward index, backward column), sorted: the pin board's order (logits are -1 in the graph, 444 in runs)
    order = sorted((e.matrix_index[0], e.matrix_index[1] % 445) for e in graph.edges.values())
    where = {e: i for i, e in enumerate(order)}
    # the same edges as a graph, for the 3D model: node names, and each edge's ends and which input of a head it feeds
    by = {(e.matrix_index[0], e.matrix_index[1] % 445): e for e in graph.edges.values()}
    names = sorted({x.parent.name for x in by.values()} | {x.child.name for x in by.values()})
    nid = {name: i for i, name in enumerate(names)}
    qkv = {None: 0, "q": 1, "k": 2, "v": 3}
    graph3d = {"nodes": names, "edges": [[nid[by[e].parent.name], nid[by[e].child.name], qkv[by[e].qkv]] for e in order]}

    flips = {}
    for s in (0, 1, 2):
        rr = json.loads((R / f"run_seed{s}.json").read_text())["replay"]["rows"]
        flips[s] = [int(bool(x["strict_reversal"])) for x in rr if x["replayable"]]

    shares = json.loads((R / "loss_or_model.json").read_text())["summary"]["by_group"]["all"]
    out = {
        "gaps": gaps,
        "loss": {k: sum(map(abs, g)) / len(g) for k, g in gaps.items()},
        "full": full,
        "edges_total": len(order),
        "budget": len(path[0]),
        "example": ex,
        "sentence": {"prompt": row["prompt"], "right": choices[row["answerKey"]], "wrong": choices[1 - row["answerKey"]]},
        "pins": {"n": len(order), "s0": sorted(where[e] for e in path[0])},
        "graph": graph3d,
        "flips": flips,
        "shares": {"start_effect": round(shares["loss_share"], 4), "other_order": round(shares["loss_share_other_order"], 4)},
    }
    OUT.write_text("window.DATA = " + json.dumps(out) + ";\n")
    print(f"losses {[round(v, 3) for v in out['loss'].values()]} (run: start {run['start_loss']:.3f}, "
          f"swap 7 {run['accepted'][6]['loss_before']:.3f} -> {run['accepted'][6]['loss_after']:.3f}, "
          f"swap 8 {sw8['loss_before']:.3f} -> {sw8['loss_after']:.3f}); example {ex}: {out['sentence']['prompt']!r}; "
          f"{sum(map(sum, flips.values()))} of {sum(map(len, flips.values()))} kept swaps reversed")


if __name__ == "__main__":
    main()
