"""EAP-IG-inputs edge scores for GPT-2 small on IOI, with MIB's settings for its baseline
(replicate.sh): 1,000 training prompts, batch 20, 5 integration steps, patching. Run on the
CPU. The search starts from the top-k of these scores, as the paper's warm start does."""

import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, "src")
from setup_model import load_data, load_model, new_graph  # noqa: E402
from eap.attribute import attribute  # noqa: E402
from MIB_circuit_track.metrics import get_metric  # noqa: E402

model = load_model(dev="cpu")
graph = new_graph(model)
data, loader = load_data(model, "train", 1000, 20)
metric = get_metric("logit_diff", "ioi", model.tokenizer, model)
t = time.time()
attribute(model, graph, loader, partial(metric, mean=True, loss=True), "EAP-IG-inputs", "patching",
          ig_steps=5, intervention_dataloader=loader)
Path("results").mkdir(exist_ok=True)
graph.to_json("results/eap_ig_inputs_gpt2_ioi.json")
print(f"EAP-IG-inputs on {len(data)} prompts: {time.time() - t:.0f}s; saved results/eap_ig_inputs_gpt2_ioi.json")
