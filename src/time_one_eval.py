"""How long does scoring one circuit take on this Mac? (Before committing to 4,000 of them.)"""

import sys
import time

import torch

sys.path.insert(0, "src")
from setup_model import device, load_data, load_model, new_graph, per_prompt_metric  # noqa: E402
from eap.evaluate import evaluate_baseline, evaluate_graph  # noqa: E402

dev = sys.argv[1] if len(sys.argv) > 1 else device()
bs = int(sys.argv[2]) if len(sys.argv) > 2 else 50
model = load_model(dev=dev)
graph = new_graph(model)
print("edges in GPT-2 small:", int(graph.real_edge_mask.sum()))
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
data, loader = load_data(model, "train", n, bs)
print("training prompts:", len(data))
metric = per_prompt_metric(model)

t = time.time()
full = evaluate_baseline(model, loader, metric)
print(f"full model on {len(data)} prompts: {time.time() - t:.1f}s; mean logit diff {full.mean():.3f}")

graph.scores = torch.randn_like(graph.scores)     # any 162-edge circuit will do for timing
graph.apply_topn(162, absolute=True)
for i in range(2):
    t = time.time()
    out = evaluate_graph(model, graph, loader, metric, quiet=True)
    print(f"one circuit on {len(data)} prompts ({dev}, batch {bs}): {time.time() - t:.1f}s; mean {out.mean():.3f}")
