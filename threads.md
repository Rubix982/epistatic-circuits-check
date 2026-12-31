# Threads

Open questions this check raised. One line each; the card in CARD.md is the only one being worked.

### T-001 · Does the epistasis hold across several models, run through NDIF?

**Status:** open
**Parent:** E-001
**Opened:** 2026-12-29
**Question:** NDIF serves GPT-2, Llama-3.1-8B and Thinking Machines' Inkling-2-Mini warm (checked 2026-12-29); the search is forward-only, but the EAP-IG warm start needs gradients, which NDIF refused for this account (edit-reach E-047), and one run is 4,000 circuit scorings, so it needs an nnsight version of edge-level scoring, a gradient-free warm start, and a measured time per remote scoring first.
**Answer:** —

### T-002 · Does our search reproduce the paper's own case, Qwen-2.5-0.5B IOI at 0.1%?

**Status:** open
**Parent:** E-001
**Opened:** 2026-12-29
**Question:** Qwen-2.5-0.5B fits this Mac; matching the paper's 0.33 → 0.76–0.87 and 44/167 reversed would validate the implementation on the exact case the paper reports.
**Answer:** —

### T-003 · What is a circuit in Inkling-2-Mini?

**Status:** open
**Parent:** T-001
**Opened:** 2026-12-29
**Question:** MIB's edge graph assumes a standard stack of attention heads and MLPs; Inkling-2-Mini's architecture would need its own graph before any circuit search on it means anything.
**Answer:** —

### T-004 · Do two knowledge edits' effects on a two-hop answer add?

**Status:** open
**Parent:** E-001
**Opened:** 2026-12-29
**Question:** Replay-style test for edit-reach: measure one edit's effect on a two-hop answer alone and after a second edit; if the effects do not add, delivery at the edited layer cannot predict the downstream effect.
**Answer:** —

### T-005 · Does what an edit writes predict its success better than where it writes?

**Status:** open
**Parent:** T-004
**Opened:** 2026-12-29
**Question:** Hase et al. (2023, arXiv 2301.04213) found per-fact causal-tracing localization does not predict the best layer to edit, while the layer chosen does; whether properties of the written vector itself (ROME's optimised v*) predict success better than its location was not tested there.
**Answer:** —

### T-006 · Do the reversals come from the removed edge rather than the added one?

**Status:** answered
**Parent:** E-001
**Opened:** 2026-12-29
**Question:** The 36 reversed swaps gained a median 0.0027 where accepted and cost a median 0.051 at the start. Replaying only the removal, and only the addition, on the starting circuit (72 scorings, about 5 minutes) would show whether the cost sits in edges the evolved circuit had stopped needing.
**Answer:** Yes, for 31 of 36: the removal alone carries the cost at the start, and was nearly free where kept (9 of 31 helped there). See card E-002 and NOTEBOOK.md, E-002.

### T-007 · Is the 47% strict-reversal share stable across seeds?

**Status:** answered
**Parent:** E-001
**Opened:** 2026-12-29
**Question:** E-001 ran one seed (about 4 h on CPU); the paper pools three, and our share is three times its Qwen share, so two more seeds would say whether 47% is the model and budget or this one trajectory.
**Answer:** Stable enough: 47%, 43% and 33%, pooled 81 of 197 (41%); seed 0 was the highest (card E-005).

### T-008 · Across all accepted swaps, how much of the search's gain comes from removals?

**Status:** answered
**Parent:** T-006
**Opened:** 2026-12-29
**Question:** In the 36 reversed swaps, 93% of the gain where kept came from the removal and the added edges were nearly inert; if that holds for all 233, the search mostly works by deletion, with the fixed edge count forcing an inert addition (about 466 scorings, ~35 minutes).
**Answer:** Removals carry 81% of the total gain, but almost all of it in the first 25 swaps; from swap 51 on, additions carry all of it. See card E-003 and NOTEBOOK.md, E-003.

### T-009 · Are the search's early deletions the starting circuit's negative-score edges?

**Status:** answered
**Parent:** T-008
**Opened:** 2026-12-29
**Question:** The first 10 swaps take 71% of the gain by deleting edges from EAP-IG's top-162; MIB picks edges by absolute attribution score, so edges with large negative scores get in, and checking the sign of the removed edges' scores needs no forward passes.
**Answer:** Partly: 57% of early-deleted edges are negative vs 39% of the start (card E-004, in between). By size the large ones are negative, including 10.7 → logits in swap 7; that reading is post hoc and becomes T-010.

### T-010 · In seeds 1 and 2, are the large early deletions negative-score edges again?

**Status:** answered
**Parent:** T-009
**Opened:** 2026-12-29
**Question:** E-004 saw after the fact that seed 0's largest early deletions were negative-score edges, above all head 10.7 → logits (a third of all gain); seeds 1 and 2, started after the predictions were written, test that out of sample.
**Answer:** Partly. Seed 1 deleted 10.7 → logits at swap 3; seed 2 never did and kept it to the end, after cutting 10.7's query inputs instead. Predictions 2 and 3 hold in both (EXPECTATIONS.md, Test 11).

### T-011 · Is the low agreement near the start (0.46) caused by the large early deletions?

**Status:** answered
**Parent:** E-001
**Opened:** 2026-12-29
**Question:** Distance d counts swaps, but swap 7 alone changed the loss by 0.555, so "15 swaps from the start" may be far from it; measuring distance by how much the circuit had changed (loss or active edges) instead of by swap count needs only the stored replay rows.
**Answer:** Yes on seed 0: swaps 1–7 agree at 0.96, swaps 8–15 at −0.04 (card E-006); swaps 7 and 9 both cut head 10.7 off, and the second is worth little.

### T-012 · After which swap did each reversed deletion stop mattering?

**Status:** answered
**Parent:** T-006
**Opened:** 2026-12-29
**Question:** The draft's header says the rest of the circuit "took over" the deleted edges' work, which is inferred; replaying each removal on the circuits along the path (for swap 19, 19 scorings) would show which swap switched its cost off, for example whether 10.1 → logits stopped mattering right after swap 7 removed 10.7 → logits.
**Answer:** One swap did it: 30 of 31 switch off sharply, all at swap 7, including swap 19 (card E-007, `results/switch_off_seed0.json`). Raised T-014.

### T-013 · In seed 2, did cutting head 10.7's input first make its output edge cheap to keep?

**Status:** answered
**Parent:** T-010
**Opened:** 2026-12-29
**Question:** Seed 2's swap 6 (gain 0.38) removed 9.9 → 10.7's query, and through swap 47 the 10.7 → logits edge was never removed; seed 0 (E-006) showed the second of these two cuts is worth little once the first is made, so is 10.7 → logits worth little on seed 2's circuit after swap 6? (one removal scored along seed 2's path, after the seeds finish)
**Answer:** Yes, worth within ±0.03 from swap 6 to about swap 140, but the fall from 1.23 was spread over seed 2's first six swaps, not one cut; late in the run the edge turns useful (card E-008, `results/edge_along_path.json`).

### T-014 · Are the reversals in what a swap does to the logit difference, or in the loss's absolute value?

**Status:** answered
**Parent:** T-012
**Opened:** 2026-12-30
**Question:** Swap 7 switched off 30 deletions at once, some with no path into the head it cut; the loss is |circuit − full model| per prompt, so a swap with the same effect on the logit difference can help or hurt depending on which side of the full model's value the circuit sits, and that would be epistasis in the loss rather than in the model.
**Answer:** Mostly the loss: 90% of the summed swing over the 81 strict reversals (61% measured the other way round); the start circuit is below the full model on 91% of prompts and every reversal was kept on a circuit near it (card E-009, `results/loss_or_model.json`).

### T-015 · Is GPT-2's circuit additive on the signed logit difference, so that an attribution ranking on it would hold up?

**Status:** answered
**Parent:** T-014
**Opened:** 2026-12-30
**Question:** The paper concludes edges have no context-free values from the loss; if the swaps' effects on each prompt's signed logit difference stay close along the path, a ranking on the signed quantity, with the absolute value handled at the end, might work where the paper says attribution cannot (the replay of E-009 on the signed effects, all replayable swaps, not only reversals).
**Answer:** No for the late swaps, [E-010]: a ranking made once on the per-prompt signed effect, scored at the current circuit, predicts the gains of the first 60 swaps at 0.65 (the paper's statistic 0.32) but of later swaps at 0.26 (0.04); the effects themselves change late in the search.

### T-016 · Does the same hold in the paper's own setting, Qwen-2.5-0.5B at 0.1%?

**Status:** parked (2026-12-31: the user chose to stop spending time on this paper; resume with a GPU or NDIF and their OK, running src/loss_or_model.py and src/signed_ranking.py on a Qwen-2.5-0.5B run at 0.1%)
**Parent:** T-014
**Opened:** 2026-12-30
**Question:** All of E-009 is GPT-2 at 0.5%; the paper's 14% may sit on a circuit that starts nearer the full model's value, so the split could come out differently there (needs a GPU or NDIF, and the user's OK for NDIF).
**Answer:** —
