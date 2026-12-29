"""GPT-2 small, the MIB IOI data and the edge graph, set up the way MIB's own scripts set them up."""

from __future__ import annotations

import torch
from transformer_lens import HookedTransformer

from eap.graph import Graph
from MIB_circuit_track.dataset import HFEAPDataset
from MIB_circuit_track.metrics import get_metric


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(name: str = "gpt2-small", dev: str | None = None) -> HookedTransformer:
    model = HookedTransformer.from_pretrained(name, device=dev or device())
    model.cfg.use_split_qkv_input = True     # as in MIB's run_attribution.py
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True
    return model


def load_data(model: HookedTransformer, split: str, n: int, batch_size: int):
    dataset = HFEAPDataset("mib-bench/ioi", model.tokenizer, split=split, task="ioi", model_name="gpt2", num_examples=n)
    return dataset, dataset.to_dataloader(batch_size=batch_size)


def per_prompt_metric(model: HookedTransformer):
    """Logit difference (correct name minus the other name) for every prompt, not averaged."""
    metric = get_metric("logit_diff", "ioi", model.tokenizer, model)
    return lambda *args, **kw: metric(*args, mean=False, loss=False)


def new_graph(model: HookedTransformer) -> Graph:
    return Graph.from_model(model)
