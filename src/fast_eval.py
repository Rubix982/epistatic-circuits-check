"""Score an edge circuit of GPT-2 the way MIB does, without rerunning the whole model.

MIB's evaluate_graph scores a circuit by running the counterfactual prompt, then the
clean prompt with every edge outside the circuit carrying its counterfactual value. The
input to any component v is then

    in_v = sum over all upstream u of h_u(counterfactual)                    (the counterfactual run's own input to v)
         + sum over upstream u whose edge (u, v) is kept of [h_u(circuit) - h_u(counterfactual)]

and a component whose incoming edges are all ablated computes exactly what it computed in
the counterfactual run. So only the components inside the circuit need computing, from the
counterfactual run's cached inputs plus the differences their kept edges carry.

Two more savings, both exact. A clean prompt and its counterfactual are the same tokens up
to the first position where they differ (the second name, in IOI), and attention only looks
back, so before that position every component computes what it computed in the
counterfactual run: only positions from there on are computed (keys and values before it
come from the counterfactual run's inputs). Prompts are batched in order of that position,
so a batch starts late. The counterfactual run is cached once; results are returned in the
original prompt order.

The result must equal MIB's evaluate_graph prompt by prompt (check_fast_eval.py), or it is
not used.

Graph layout (eap.graph.Graph): forward (source) index 0 is the input; layer l's heads are
1 + l*(H+1) + h and its MLP is 1 + l*(H+1) + H. Backward (destination) index for head h's
q, k, v input in layer l is l*(3H+1) + {0,1,2}*H + h, the MLP's is l*(3H+1) + 3H, and the
logits' is the last.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import Tensor

from eap.utils import tokenize_plus


@dataclass
class Batch:
    start: int             # first position where any prompt in the batch differs from its counterfactual
    mask: Tensor           # (b, p) attention mask, right padded
    last: Tensor           # (b,) index of the last real token
    labels: Tensor         # (b, 2) correct and contrast token ids
    clean_in: Tensor       # (b, p, d) clean input node output (token + position embeddings)
    corr_in: Tensor        # (b, p, d) counterfactual input node output
    corr_mid: List[Tensor] # per layer: counterfactual input to the MLP (resid_mid)
    corr_mlp: List[Tensor] # per layer: counterfactual MLP output
    corr_z: List[Tensor]   # per layer: counterfactual head z, (b, p, H, d_head)
    corr_final: Tensor     # (b, d) counterfactual final residual at the last token
    full_diff: Tensor      # (b,) full model's logit difference on the clean prompt


class FastScorer:
    def __init__(self, model, dataloader, device: str = "cpu", batch_size: int = 100):
        self.model, self.device = model, device
        cfg = model.cfg
        self.L, self.H, self.dh = cfg.n_layers, cfg.n_heads, cfg.d_head
        self.batches: List[Batch] = []
        items = [(c, x, list(lab)) for clean, corr, labels in dataloader for c, x, lab in zip(clean, corr, labels)]
        # where each clean prompt first differs from its counterfactual
        clean_all, _, lengths_all, _ = tokenize_plus(model, [c for c, _, _ in items])
        corr_all, _, _, _ = tokenize_plus(model, [x for _, x, _ in items])
        assert clean_all.shape == corr_all.shape, "clean and counterfactual must align token by token"
        differ = clean_all != corr_all
        first = torch.where(differ.any(1), differ.float().argmax(1), lengths_all - 1)
        self.order = sorted(range(len(items)), key=lambda i: (int(first[i]), int(lengths_all[i])))
        names = (["hook_embed", "hook_pos_embed", f"blocks.{self.L - 1}.hook_resid_post"]
                 + [f"blocks.{l}.hook_resid_mid" for l in range(self.L)]
                 + [f"blocks.{l}.hook_mlp_out" for l in range(self.L)]
                 + [f"blocks.{l}.attn.hook_z" for l in range(self.L)])
        with torch.inference_mode():
            for i in range(0, len(items), batch_size):
                idx = self.order[i:i + batch_size]
                clean = [items[j][0] for j in idx]
                corrupted = [items[j][1] for j in idx]
                labels = torch.tensor([items[j][2] for j in idx], device=device)
                clean_tokens, mask, lengths, _ = tokenize_plus(model, clean)
                corr_tokens, corr_mask, _, _ = tokenize_plus(model, corrupted)
                assert clean_tokens.shape == corr_tokens.shape
                last = (lengths - 1).to(device)
                _, cache = model.run_with_cache(corr_tokens, attention_mask=corr_mask, names_filter=lambda n: n in names)
                clean_logits, clean_cache = model.run_with_cache(
                    clean_tokens, attention_mask=mask, names_filter=lambda n: n in ("hook_embed", "hook_pos_embed"))
                rows = torch.arange(len(last), device=device)
                ll = clean_logits[rows, last]
                self.batches.append(Batch(
                    start=int(min(int(first[j]) for j in idx)),
                    mask=mask.to(device), last=last, labels=labels,
                    clean_in=(clean_cache["hook_embed"] + clean_cache["hook_pos_embed"]).clone(),
                    corr_in=(cache["hook_embed"] + cache["hook_pos_embed"]).clone(),
                    corr_mid=[cache[f"blocks.{l}.hook_resid_mid"].clone() for l in range(self.L)],
                    corr_mlp=[cache[f"blocks.{l}.hook_mlp_out"].clone() for l in range(self.L)],
                    corr_z=[cache[f"blocks.{l}.attn.hook_z"].clone() for l in range(self.L)],
                    corr_final=cache[f"blocks.{self.L - 1}.hook_resid_post"][rows, last].clone(),
                    full_diff=(ll[rows, labels[:, 0]] - ll[rows, labels[:, 1]]).clone(),
                ))
                del cache, clean_cache, clean_logits

    def _unsort(self, values: Tensor) -> Tensor:
        out = torch.empty_like(values)
        out[torch.tensor(self.order)] = values
        return out

    def full_diffs(self) -> Tensor:
        """The full model's per-prompt logit difference, in the original prompt order."""
        return self._unsort(torch.cat([b.full_diff for b in self.batches]).cpu())

    # --- index helpers -----------------------------------------------------------------

    def head_index(self, l: int, h: int) -> int:
        return 1 + l * (self.H + 1) + h

    def mlp_index(self, l: int) -> int:
        return 1 + l * (self.H + 1) + self.H

    def qkv_column(self, l: int, letter: int, h: int) -> int:
        return l * (3 * self.H + 1) + letter * self.H + h

    def mlp_column(self, l: int) -> int:
        return l * (3 * self.H + 1) + 3 * self.H

    # --- one circuit ---------------------------------------------------------------------

    @torch.inference_mode()
    def logit_diffs(self, in_graph: Tensor, nodes_in_graph: Tensor) -> Tensor:
        """Per-prompt logit difference of the circuit given by a pruned graph's matrices,
        in the original prompt order."""
        in_graph = in_graph.bool().cpu()
        nodes = nodes_in_graph.bool().cpu()
        sources = {col: in_graph[:, col].nonzero().flatten().tolist()
                   for col in range(in_graph.shape[1]) if in_graph[:, col].any()}
        return self._unsort(torch.cat([self._batch(b, sources, nodes) for b in self.batches]).cpu())

    @staticmethod
    def _input(base: Tensor, col: int, sources, diffs) -> Tensor:
        x = base
        for f in sources.get(col, ()):
            x = x + diffs[f]
        return x

    def _batch(self, b: Batch, sources, nodes) -> Tensor:
        m, s = self.model, b.start
        diffs = {0: (b.clean_in - b.corr_in)[:, s:]}     # the input node always carries the clean prompt
        p = b.mask.shape[1]
        for l in range(self.L):
            base = b.corr_in if l == 0 else b.corr_mid[l - 1] + b.corr_mlp[l - 1]
            suffix = base[:, s:]
            heads = [h for h in range(self.H) if nodes[self.head_index(l, h)]]
            if heads:
                blk = m.blocks[l]
                hs = torch.tensor(heads, device=base.device)
                q_in = torch.stack([self._input(suffix, self.qkv_column(l, 0, h), sources, diffs) for h in heads], 2)
                k_in = torch.stack([self._input(suffix, self.qkv_column(l, 1, h), sources, diffs) for h in heads], 2)
                v_in = torch.stack([self._input(suffix, self.qkv_column(l, 2, h), sources, diffs) for h in heads], 2)
                q = torch.einsum("bphd,hde->bphe", blk.ln1(q_in), m.W_Q[l][hs]) + m.b_Q[l][hs]
                k = torch.einsum("bphd,hde->bphe", blk.ln1(k_in), m.W_K[l][hs]) + m.b_K[l][hs]
                v = torch.einsum("bphd,hde->bphe", blk.ln1(v_in), m.W_V[l][hs]) + m.b_V[l][hs]
                if s > 0:   # keys and values before the first difference: the counterfactual run's own
                    pre = blk.ln1(base[:, :s])
                    k = torch.cat([torch.einsum("bpd,hde->bphe", pre, m.W_K[l][hs]) + m.b_K[l][hs], k], 1)
                    v = torch.cat([torch.einsum("bpd,hde->bphe", pre, m.W_V[l][hs]) + m.b_V[l][hs], v], 1)
                scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / blk.attn.attn_scale
                q_pos = torch.arange(s, p, device=base.device)[:, None]
                k_pos = torch.arange(p, device=base.device)[None, :]
                allowed = (k_pos <= q_pos)[None, None] & b.mask.bool()[:, None, None, :]
                scores = scores.masked_fill(~allowed, float("-inf"))
                pattern = torch.softmax(scores, dim=-1)
                pattern = torch.where(torch.isnan(pattern), torch.zeros_like(pattern), pattern)
                z = torch.einsum("bhqk,bkhe->bqhe", pattern, v)
                result = torch.einsum("bqhe,hem->bqhm", z, m.W_O[l][hs])
                corr = torch.einsum("bqhe,hem->bqhm", b.corr_z[l][:, s:, hs], m.W_O[l][hs])
                for i, h in enumerate(heads):
                    diffs[self.head_index(l, h)] = result[:, :, i] - corr[:, :, i]
            if nodes[self.mlp_index(l)]:
                x = self._input(b.corr_mid[l][:, s:], self.mlp_column(l), sources, diffs)
                diffs[self.mlp_index(l)] = m.blocks[l].mlp(m.blocks[l].ln2(x)) - b.corr_mlp[l][:, s:]
        rows = torch.arange(len(b.last), device=b.last.device)
        final = b.corr_final.clone()
        for f in sources.get((3 * self.H + 1) * self.L, ()):      # the logits' input column
            final = final + diffs[f][rows, b.last - s]
        resid = m.ln_final(final[:, None, :])[:, 0]
        w = m.W_U[:, b.labels[:, 0]].T - m.W_U[:, b.labels[:, 1]].T
        bias = m.b_U[b.labels[:, 0]] - m.b_U[b.labels[:, 1]]
        return (resid * w).sum(-1) + bias
