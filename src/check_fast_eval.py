"""The fast scorer must agree with MIB's evaluate_graph, prompt by prompt, before it is used.

Circuits compared on the same training prompts: the empty circuit, the full model, the top
32 / 162 / 650 / 3,249 edges by |EAP-IG-inputs score| (MIB's selection and pruning), and five
single mutations of the 162-edge circuit drawn by the search's own mutation operator. Writes
results/check_fast_eval.json. The run is used only if every gap is below 1e-3.
"""

import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "src")
from setup_model import load_data, load_model, new_graph, per_prompt_metric  # noqa: E402
from fast_eval import FastScorer  # noqa: E402
from aes import Objective, Topology, mutate  # noqa: E402
from eap.evaluate import evaluate_graph  # noqa: E402
from eap.graph import Graph  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
model = load_model(dev="cpu")
data, loader = load_data(model, "train", n, 25)
metric = per_prompt_metric(model)
fast = FastScorer(model, loader, device="cpu")
scores_graph = Graph.from_json("results/eap_ig_inputs_gpt2_ioi.json")
objective = Objective(fast, lambda: new_graph(model), torch.zeros(n))


def from_edges(S):
    g, _ = objective.pruned(S)
    return g


circuits = [("empty", frozenset()), ]
for k in (32, 162, 650, 3249):
    g = Graph.from_json("results/eap_ig_inputs_gpt2_ioi.json")
    g.apply_topn(k, absolute=True, prune=False)
    circuits.append((f"EAP-IG top {k}", frozenset(tuple(x) for x in g.in_graph.nonzero().tolist())))
topo = Topology(new_graph(model))
rng = random.Random(1)
S162 = circuits[2][1]
for i in range(5):
    S, (rem, add) = mutate(S162, topo, scores_graph.scores, 0.7, 0.5, rng)
    circuits.append((f"top 162, mutation {i + 1} ({len(rem)} out, {len(add)} in)", S))

rows = []
for label, S in circuits:
    g = from_edges(S)
    t = time.time()
    ref = evaluate_graph(model, g, loader, metric, quiet=True)
    t_ref = time.time() - t
    t = time.time()
    mine = fast.logit_diffs(g.in_graph, g.nodes_in_graph)
    t_mine = time.time() - t
    gap = (ref - mine.cpu()).abs()
    rows.append({"circuit": label, "active_edges": int(g.in_graph.sum()), "nodes": int(g.nodes_in_graph.sum()),
                 "mib_mean": round(ref.mean().item(), 5), "fast_mean": round(mine.mean().item(), 5),
                 "max_abs_gap": gap.max().item(), "mib_seconds": round(t_ref, 2), "fast_seconds": round(t_mine, 3)})
    print(rows[-1])
full = new_graph(model)
full.in_graph[:] = full.real_edge_mask
full.nodes_in_graph[:] = True
full.prune()
ref = evaluate_graph(model, full, loader, metric, quiet=True)
mine = fast.full_diffs()
rows.append({"circuit": "full model", "max_abs_gap": (ref - mine).abs().max().item()})
print(rows[-1])
ok = all(r["max_abs_gap"] < 1e-3 for r in rows)
Path("results/check_fast_eval.json").write_text(json.dumps({"prompts": n, "passed": ok, "rows": rows}, indent=1))
print("PASSED" if ok else "FAILED")
