"""Attribution-guided evolutionary search (AES), as the paper's Algorithms 1 and 2 and
Appendix A describe it.

A circuit S is a set of B edges (the warm start's unpruned edge count). Each generation
makes λ children by single mutations and keeps the best child only if its loss is strictly
lower. The loss is the mean absolute gap between the circuit's and the full model's
per-prompt logit difference on the training prompts (Eq. 8). Every candidate is pruned the
way MIB prunes before it is scored, and losses are cached by pruned circuit.

Mutations (Algorithm 2), with R_in the nodes reachable from the input through S and R_out
the nodes that reach the logits through S:
- swap (probability π): add an edge (u, v) not in S with u in R_in and v in R_out, drawn in
  proportion to |attribution| with probability ρ and uniformly otherwise; remove an edge
  of S drawn uniformly;
- route (1 − π): pick an internal node not on any input-to-logits path, add one incoming
  edge from R_in and one outgoing edge into R_out (same draw), remove two distinct edges
  drawn uniformly from S.
A draw with no admissible edge, or that would change |S|, is discarded and redrawn.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

import torch

Edge = Tuple[int, int]          # (forward index of the source, backward index of the target input)


class Topology:
    """Which node each backward input belongs to, which edges exist, and reachability."""

    def __init__(self, graph):
        self.real = graph.real_edge_mask.clone()
        self.f2b = graph.forward_to_backward.clone()       # (n_forward, n_backward)
        self.n_forward, self.n_backward = self.real.shape
        self.logits = self.n_backward - 1
        # the node (forward index) whose input each backward column is; the logits column has none
        self.owner = [-1] * self.n_backward
        for f in range(self.n_forward):
            for b in self.f2b[f].nonzero().flatten().tolist():
                self.owner[b] = f
        self.real_edges: List[Edge] = [tuple(x) for x in self.real.nonzero().tolist()]
        self.by_source: Dict[int, List[Edge]] = {}
        self.by_target_node: Dict[int, List[Edge]] = {}
        for u, b in self.real_edges:
            self.by_source.setdefault(u, []).append((u, b))
            self.by_target_node.setdefault(self.owner[b], []).append((u, b))   # -1 = logits

    def reach(self, S: FrozenSet[Edge]) -> Tuple[set, set]:
        """R_in (forward nodes reachable from the input) and R_out (forward nodes that reach
        the logits; -1 stands for the logits themselves), through the edges of S."""
        r_in = {0}
        changed = True
        while changed:
            changed = False
            for u, b in S:
                v = self.owner[b]
                if u in r_in and v != -1 and v not in r_in:
                    r_in.add(v)
                    changed = True
        r_out = {-1}
        changed = True
        while changed:
            changed = False
            for u, b in S:
                if self.owner[b] in r_out and u not in r_out:
                    r_out.add(u)
                    changed = True
        return r_in, r_out


def sample(candidates: List[Edge], scores: torch.Tensor, rho: float, rng: random.Random) -> Optional[Edge]:
    if not candidates:
        return None
    if rng.random() < rho:
        w = [abs(float(scores[u, b])) for u, b in candidates]
        if sum(w) > 0:
            return rng.choices(candidates, weights=w, k=1)[0]
    return rng.choice(candidates)


def mutate(S: FrozenSet[Edge], topo: Topology, scores: torch.Tensor, pi: float, rho: float,
           rng: random.Random, max_tries: int = 200) -> Tuple[FrozenSet[Edge], Tuple[Tuple[Edge, ...], Tuple[Edge, ...]]]:
    """One mutation: the new circuit, and (edges removed, edges added)."""
    r_in, r_out = topo.reach(S)
    S_list = sorted(S)
    for _ in range(max_tries):
        if rng.random() < pi:                                            # swap
            cands = [(u, b) for u in r_in for (u2, b) in topo.by_source.get(u, ())
                     if (u, b) not in S and (b == topo.logits or topo.owner[b] in r_out)]
            add = sample(cands, scores, rho, rng)
            if add is None:
                continue
            rem = rng.choice(S_list)
            new = (S - {rem}) | {add}
            if len(new) != len(S):
                continue
            return frozenset(new), ((rem,), (add,))
        else:                                                            # route
            on_path = r_in & r_out
            internal = [v for v in range(1, topo.n_forward) if v not in on_path]
            if not internal:
                continue
            v = rng.choice(internal)
            ins = [(u, b) for (u, b) in topo.by_target_node.get(v, ()) if u in r_in and (u, b) not in S]
            outs = [(v2, b) for (v2, b) in topo.by_source.get(v, ())
                    if (v2, b) not in S and (b == topo.logits or topo.owner[b] in r_out)]
            e_in, e_out = sample(ins, scores, rho, rng), sample(outs, scores, rho, rng)
            if e_in is None or e_out is None or len(S_list) < 2:
                continue
            rem = tuple(rng.sample(S_list, 2))
            new = (S - set(rem)) | {e_in, e_out}
            if len(new) != len(S):
                continue
            return frozenset(new), (rem, (e_in, e_out))
    raise RuntimeError("no admissible mutation found")


@dataclass
class Accepted:
    generation: int
    removed: Tuple[Edge, ...]
    added: Tuple[Edge, ...]
    loss_before: float
    loss_after: float


@dataclass
class Run:
    start: FrozenSet[Edge]
    final: FrozenSet[Edge]
    start_loss: float
    final_loss: float
    accepted: List[Accepted] = field(default_factory=list)
    losses: List[float] = field(default_factory=list)       # parent loss after each generation
    evaluations: int = 0
    cache_hits: int = 0


class Objective:
    """Loss of a circuit (Eq. 8), cached by its pruned edge set."""

    def __init__(self, scorer, graph_factory, target: torch.Tensor):
        self.scorer, self.graph_factory, self.target = scorer, graph_factory, target
        self.cache: Dict[FrozenSet[Edge], torch.Tensor] = {}
        self.evaluations = self.hits = 0

    def pruned(self, S: FrozenSet[Edge]):
        g = self.graph_factory()
        g.in_graph[:] = False
        for u, b in S:
            g.in_graph[u, b] = True
        out = g.in_graph.any(dim=1)
        inn = (g.in_graph.any(dim=0).float() @ g.forward_to_backward.float().T) > 0
        inn[0] = True
        g.nodes_in_graph[:] = out & inn
        g.prune()
        key = frozenset(tuple(x) for x in g.in_graph.nonzero().tolist())
        return g, key

    def diffs(self, S: FrozenSet[Edge]) -> torch.Tensor:
        """Per-prompt logit differences of S (pruned), cached."""
        g, key = self.pruned(S)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.evaluations += 1
        d = self.scorer.logit_diffs(g.in_graph, g.nodes_in_graph).cpu()
        self.cache[key] = d
        return d

    def per_prompt_loss(self, S: FrozenSet[Edge]) -> torch.Tensor:
        return (self.diffs(S) - self.target).abs()

    def loss(self, S: FrozenSet[Edge]) -> float:
        return self.per_prompt_loss(S).mean().item()


def search(S0: FrozenSet[Edge], objective: Objective, topo: Topology, scores: torch.Tensor, seed: int,
           generations: int = 800, children: int = 5, pi: float = 0.7, rho: float = 0.5,
           log_every: int = 50, log=print, checkpoint=None) -> Run:
    rng = random.Random(seed)
    S, L = S0, objective.loss(S0)
    run = Run(start=S0, final=S0, start_loss=L, final_loss=L)
    for t in range(1, generations + 1):
        kids = [mutate(S, topo, scores, pi, rho, rng) for _ in range(children)]
        scored = [(objective.loss(k), k, m) for k, m in kids]
        best_loss, best, (removed, added) = min(scored, key=lambda x: x[0])
        if best_loss < L:
            run.accepted.append(Accepted(t, removed, added, L, best_loss))
            S, L = best, best_loss
        run.losses.append(L)
        if log_every and t % log_every == 0:
            log(f"generation {t}: loss {L:.4f}, {len(run.accepted)} accepted, "
                f"{objective.evaluations} circuits scored, {objective.hits} cached")
            if checkpoint:
                run.final, run.final_loss = S, L
                checkpoint(run, t)
    run.final, run.final_loss = S, L
    run.evaluations, run.cache_hits = objective.evaluations, objective.hits
    return run
