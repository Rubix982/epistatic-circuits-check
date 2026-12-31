# CARD

One card open at a time. Closes with a number, or a sentence that could have come out the other way.

---

## E-001 · Do edges in GPT-2's IOI circuit lose their value when the rest of the circuit changes?

**Status:** closed 2026-12-29 · holds: 36 of 76 replayable swaps (47%) strictly reversed; 13 of 76 (17%) with identical wiring
**Opened:** 2026-12-29
**From:** a Scout pick: [Evolutionary Search for Epistatic Circuits in LLMs](https://arxiv.org/abs/2612.35760), Papers funded by NSF, published 2026-12-21
**Why picked:** I want to explore "Epistatic Circuits"

**1. Where we are.**
The paper measures epistasis on one model at one budget only. In Qwen-2.5-0.5B, on indirect object identification (IOI), at 0.1% of edges, its search accepted 167 mutations that can also be applied to the starting circuit. Replayed there, 44 of them (26%) make the starting circuit worse, 24 of those by more than two standard errors. How well a mutation's effect at the start predicts its effect where it was accepted falls from a rank correlation of 0.95 (first 15 mutations) to 0.28 (more than 60 mutations in). On GPT-2 small IOI at 0.5% of edges, the same search lifts held-out faithfulness from 0.53 to 0.92, but the paper reports no epistasis numbers for GPT-2.

**2. What we are doing.**
Run the paper's search (Algorithm 1, the settings in its Table 2: 5 children per generation, 800 generations, swap probability 0.7, attribution-weighted proposals half the time, MIB's 1,000 IOI training prompts) once on GPT-2 small at the 0.5% budget (162 edges), starting from MIB's EAP-IG circuit. Then apply every accepted mutation to the starting circuit and measure its effect there.

Before the epistasis count means anything, the search has to work: if the run does not reach a held-out faithfulness of at least 0.85 (the paper reports 0.90–0.94), the card closes on that number instead, as "the search could not be reproduced".

**3. Why.**
Whether "an edge has no value of its own, only a value in a context" is a property of circuits in general or of Qwen at 0.1%. The paper says it is "a property of the landscape", from one landscape. After this we know whether a second model, at the budget where search helps it most, behaves the same way.

**4. What is affected.**
Only this writeup's verdict on the paper's Section 6.1. No earlier result of ours rests on it. If the search does not reproduce, the writeup reports that and makes no epistasis claim.

**5. Conclusion.**
A mutation counts as reversed when it lowers the loss where search accepted it but raises the loss on the starting circuit by more than two standard errors (paired over the training prompts), the paper's own strict count.
- **If** at least 10% of the replayable accepted mutations are reversed → we claim the paper's finding holds in a second model and budget: in GPT-2's IOI circuits too, an edge's value depends on which other edges are present, so ranking edges once cannot be trusted at this budget.
- **If not**: fewer than 3% are reversed, and the rank correlation for mutations more than 60 steps in stays at 0.8 or above → we claim GPT-2 IOI at 0.5% is close to additive, so the paper's epistasis is not a general property of circuits. Between 3% and 10%, we report the number as weaker epistasis than in Qwen and claim neither.

**6. If not done.**
The paper's epistasis claim stays a single-model observation, and a writeup about it could only restate it. Nothing of ours breaks.

**Closed (2026-12-29, 15:13).** The gate passed: held-out faithfulness 0.525 → 0.911. 76 of
the 233 accepted swaps were replayable on the starting circuit, and 36 of them (47%) made it
worse by more than two standard errors. That puts the card on the "holds" branch. A wiring
check added after the result was seen (`src/explain_reversals.py`) sets aside reversals that
pruning alone can explain. 13 of 76 (17%) remain, still above 10%. The rank correlation beyond
60 swaps is 0.10. Limits: one seed, against the paper's three. Details are in `NOTEBOOK.md`
(Results), `EXPECTATIONS.md` (outcomes) and `results/run_seed0.json`. New threads: T-006, T-007.

---

## E-002 · Do the reversed swaps hurt the starting circuit through the edge they remove?

**Status:** closed 2026-12-29 15:38 · claim: 31 of 36 reversals are removal-driven; all 31 removals nearly free where kept (9 helped)
**Opened:** 2026-12-29
**From:** thread T-006, raised by E-001's result

**1. Where we are.**
In E-001, 36 of the 76 swaps that could be replayed on the starting circuit made it worse by more than two standard errors. Where the search kept them, they had improved the loss by a median of 0.0027; at the start they cost a median of 0.051. In 8 of the 36, no added edge is active at the start, so for those the cost is the removal by construction.

**2. What we are doing.**
For each of the 36 reversed swaps, score four circuits on the 1,000 training prompts: the starting circuit with only the swap's removed edges taken out, the starting circuit with only its added edges put in, and the same two changes made to the circuit where the swap was kept (144 scorings, about 12 minutes).

**3. Why.**
The notebook's explanation of the 47%, that the search deleted edges the evolved circuit had stopped needing but the starting circuit still relied on, is untested. After this we know whether the cost at the start sits in the removed edges, and whether those removals were nearly free where the swaps were kept.

**4. What is affected.**
Only the "Interpreted" paragraph of the notebook's Results and the writeup's explanation of the 47%. E-001's number and branch do not change either way.

**5. Conclusion.**
A reversal counts as *removal-driven* when taking out its removed edges alone costs the starting circuit at least half of what the whole swap costs it. A removal counts as *nearly free where kept* when it costs the kept-in circuit less than a tenth of what it costs the starting circuit.
- **If** at least 24 of the 36 reversals are removal-driven, and at least two thirds of those removals were nearly free where kept → we claim the reversals are mostly the search deleting edges the evolved circuit had stopped needing but the starting circuit relied on.
- **If not**: 12 or fewer are removal-driven → we claim the guess is wrong: the cost at the start comes mainly from the added edges, or from the two parts together, and the notebook's interpretation is withdrawn. Anything in between (13–23, or removal-driven but not nearly free where kept) → report the numbers and claim neither.

**6. If not done.**
The writeup either leaves the 47% unexplained or carries an untested guess. Nothing of ours breaks.

**Closed (2026-12-29, 15:38).** 31 of the 36 reversals are removal-driven, every one of them
beyond two standard errors at the start. All 31 removals were nearly free where the swap was
kept: 21 within two standard errors of zero, 9 improving the kept-in circuit, 1 costing it 0.0001.
Where kept, 93% of these swaps' gain came from the removal. The other 5 reversals are
addition-driven. The rebuilt kept-in circuits match the run's logged losses exactly. Details are
in `NOTEBOOK.md` (E-002) and `results/split_reversals_seed0.json`. New thread: T-008.

---

## E-003 · How much of the search's gain comes from the edges it removes?

**Status:** closed 2026-12-29 16:08 · deletion branch: removals carry 81% of the gain, almost all of it in the first 25 swaps; claim narrowed (see below)
**Opened:** 2026-12-29
**From:** thread T-008, raised by E-002's result

**1. Where we are.**
In the 36 swaps that reversed on the starting circuit, 93% of the gain where they were kept came from the removal, and the added edges were nearly inert (E-002). Those 36 were selected for hurting the start, which favours swaps whose removal matters, and they hold 0.255 of the search's 1.698 total loss reduction (15%).

**2. What we are doing.**
For each of the 233 accepted swaps, rebuild the circuit where it was kept and score it with only the swap's removed edges taken out and with only its added edges put in, on the 1,000 training prompts (up to 466 scorings, about 35 minutes; a part that pruning shows changes no active edge is counted as zero without scoring).

**3. Why.**
Unknown now whether the search improves this circuit mostly by deleting edges, with the fixed edge count forcing a near-inert addition, or whether E-002's 36 are a deletion-heavy minority. After this we know which, as a share of the total gain.

**4. What is affected.**
Only how the writeup describes what the search does. E-001's and E-002's numbers do not change either way.

**5. Conclusion.**
Measured as the summed removal effects over the summed gains of all 233 swaps:
- **If** removals carry at least two thirds of the gain → we claim the search improves GPT-2's IOI circuit at 0.5% mostly by deleting edges, and the additions are mostly placeholders forced by the fixed edge count.
- **If not**: removals carry a third or less → we claim the gain comes mainly from what the search adds, and the reversed swaps of E-002 are a deletion-heavy minority, not the typical swap. Between a third and two thirds → report the split and claim neither.

**6. If not done.**
The writeup cannot say whether "the search deletes edges the circuit no longer needs" describes the search or only its reversals. Nothing of ours breaks.

**Closed (2026-12-29, 16:08).** Removals carry 1.372 of the 1.698 total gain (81%), additions
0.284 (17%), so the card lands on its deletion branch. The claim as written also said the
additions are "mostly placeholders", and the measure did not test that: it is a statement about
swaps, and the measure is a sum over gains. Looked at per swap and over time:
- the first 10 swaps hold 71% of the gain, 99% of it from removals;
- from swap 51 on, removals contribute nothing net and additions carry all the gain;
- of the 118 swaps that gained at least 0.001, 69 are addition-driven.

The claim is narrowed to what was measured: most of the improvement comes from deleting edges
early, and the later, smaller improvements come from adding them. Lesson for the next card: a
claim about individual items needs a measure over items, not a total. Details are in
`NOTEBOOK.md` (E-003) and `results/split_all_swaps_seed0.json`. New thread: T-009.

---

## E-004 · Are the search's early deletions the starting circuit's negative-score edges?

**Status:** closed 2026-12-29 16:17 · in between: 57% of early-deleted edges negative vs 39% of the start
**Opened:** 2026-12-29
**From:** thread T-009, raised by E-003's result

**1. Where we are.**
The first 25 accepted swaps hold 80% of the search's gain, and 22 of the 25 are deletion-driven: removing their edges from the circuit improved it (E-003). The starting circuit is MIB's top 162 edges by the *absolute* value of their EAP-IG score, so edges with large negative scores are in it.

**2. What we are doing.**
Look up the EAP-IG score sign of every edge removed by a deletion-driven swap among the first 25 that gained at least 0.001, and compare the share with negative scores against the share among all 162 starting edges. Stored scores only; no forward passes.

**3. Why.**
Unknown now why EAP-IG's circuit contains edges whose removal helps this much. If they are mostly negative-score edges, the cause is the selection rule, and a reader can see it from the scores.

**4. What is affected.**
Only the "Interpreted" paragraph of the notebook's E-003 section and the writeup's explanation of the early deletions.

**5. Conclusion.**
- **If** at least half of the early-deleted edges have negative scores, and that share is at least twice the share among all 162 starting edges → we claim the early deletions are largely negative-score edges that MIB's selection by absolute score let in.
- **If not**: the early-deleted edges are no more often negative than the starting edges overall → we claim the sign does not explain the early deletions, and the candidate is withdrawn. Anything in between → report the two shares and claim neither.

**6. If not done.**
The writeup reports the early deletions without a reason for them. Nothing breaks.

**Closed (2026-12-29, 16:17).** 17 of the 30 early-deleted edges (57%) have negative scores,
against 63 of 162 (39%) in the starting circuit, so the card reports both shares and claims
neither. Seen after the result, and recorded as such: the large early deletions are negative.
All 8 edges in swaps 1–6 are negative, and swap 7 removed head 10.7's edge to the logits (score
−0.170, second largest in size). That by-size reading was not the card's measure. It becomes a
prediction for seeds 1 and 2 (Test 11, thread T-010). Details are in `NOTEBOOK.md` (E-004) and
`results/deleted_edge_signs_seed0.json`.

---

## E-005 · Do seeds 1 and 2 reproduce seed 0's reversal share?

**Status:** closed 2026-12-30 03:37 · claim: 36 of 76, 23 of 54 and 22 of 67 (47%, 43%, 33%); pooled 81 of 197, 41%; all three pass the gate
**Opened:** 2026-12-29
**From:** thread T-007

**1. Where we are.**
One run (seed 0) of the paper's search on GPT-2 small IOI at 0.5%: held-out faithfulness 0.525 → 0.911. 36 of its 76 replayable swaps (47%) strictly reverse on the starting circuit, three times the paper's 14% in Qwen. The paper pools three seeds.

**2. What we are doing.**
Run `src/run_card.py` unchanged with seeds 1 and 2, one after the other, from the same starting circuit. Then run E-001's wiring split, E-002's and E-003's splits, and E-004's sign check on each (`src/run_seeds.sh`; about 5 hours a seed, done around 02:30).

**3. Why.**
Unknown now whether 47% belongs to GPT-2 IOI at this budget or to seed 0's trajectory. After this we have the paper's three-seed design and a pooled number.

**4. What is affected.**
E-001's verdict and every number in the writeup that rests on one seed. E-002, E-003 and E-004 get a second and third trajectory.

**5. Conclusion.**
Strict reversal share per seed (paper's definition, as in E-001), and pooled over the three seeds (reversals over replayable swaps).
- **If** both new seeds pass the 0.85 gate, each is at 10% or more, and the pooled share is at least 30% → we claim GPT-2 IOI at 0.5% shows strong epistasis across seeds, well above the paper's Qwen share.
- **If not**: either new seed is below 10% → the "holds" verdict depends on the seed. We report all three and claim only the pooled number, with that caveat. All at 10% or more but pooled below 30% → holds across seeds, and seed 0 overstated the size.
A seed that fails the gate is reported as such and left out of the pooled share.

**6. If not done.**
The writeup's central number rests on one trajectory, against a paper that used three.

**Closed (2026-12-30, 03:37).** All three seeds pass the gate (held-out faithfulness 0.911,
0.929, 0.925). Strict reversals: 36 of 76 (47.4%), 23 of 54 (42.6%), 22 of 67 (32.8%); pooled 81
of 197 (41.1%). Every seed is above 10% and the pooled share above 30%, so the claim branch:
GPT-2 IOI at 0.5% shows strong epistasis across seeds, by the paper's measure, well above the
paper's Qwen share (24 of 167, 14%). Seed 0 was the highest of the three. Details in
`NOTEBOOK.md` (Seeds 1 and 2) and `results/run_seed{0,1,2}.json`.

---

## E-006 · Is the low agreement near the start caused by swap 7's large change?

**Status:** closed 2026-12-29 16:30 · claim: swaps 1–7 agree at 0.96, swaps 8–15 at −0.04
**Opened:** 2026-12-29
**From:** thread T-011

**1. Where we are.**
For the first 15 accepted swaps, the rank correlation between a swap's effect on the starting circuit and its effect where kept is 0.46 (n = 14), against the paper's 0.95. Distance is counted in swaps, but by swap 8 the loss had already fallen by 1.07 of the search's eventual 1.70, most of it from swap 7 (0.555).

**2. What we are doing.**
Split the first 15 swaps' replayable rows at swap 7 and compute the same rank correlation on each side: swaps 1–7 (n = 7, loss moved 0–0.52 from the start) and swaps 8–15 (n = 7, loss moved 1.07–1.27). Stored replay rows only.

**3. Why.**
Unknown now whether GPT-2 disagrees with the paper near the start, or whether "near the start" counted in swaps hides a circuit that had already changed a lot. Finding 7 of the draft depends on which.

**4. What is affected.**
Finding 7 of the draft and the claims-board chip on the paper's distance claim ("partly").

**5. Conclusion.**
With 7 points a side, only large differences mean anything. At n = 7, a rank correlation of 0.79 is about the 5% significance line.
- **If** swaps 1–7 agree at 0.8 or more and swaps 8–15 at 0.5 or less → we claim the low near-start agreement comes from the large early change. Counted by how far the loss had moved, agreement falls with distance as the paper says, only sooner.
- **If not**: swaps 1–7 agree at 0.5 or less → we claim agreement is low even before the large change, so it is not the explanation, and finding 7 stands as a difference from the paper. Anything else → report both numbers, claim neither, and repeat pooled over the three seeds when they land.

**6. If not done.**
Finding 7 stays the one number the writeup cannot explain.

**Closed (2026-12-29, 16:30).** Swaps 1–7 agree at 0.96 (n = 7), the paper's 0.95; swaps
8–15 at −0.04 (n = 7). The low near-start agreement comes from the large early change. Swaps 7
and 9 both cut head 10.7 off (output and query), and whichever comes first takes the gain: swap
9 is worth 1.00 on the start and 0.03 after swap 7. To repeat over the three seeds. Details are in
`NOTEBOOK.md` (E-006) and `results/near_start_split_seed0.json`.

---

## E-007 · After which swap did each reversed deletion stop mattering?

**Status:** closed 2026-12-30 03:37 · claim: 30 of 31 switch off sharply, all 30 at swap 7; swap 19 at swap 7
**Opened:** 2026-12-29
**From:** thread T-012

**1. Where we are.**
31 of the 36 reversals are deletions that cost the starting circuit a lot and cost the circuit where they were kept almost nothing (E-002). The draft's header says the rest of the circuit "took over" each deleted edge's job. That is inferred, not measured.

**2. What we are doing.**
For each of the 31 removal-driven reversals of seed 0, measure the cost of its removal along the search's path. The cost at circuit S_j is the loss of S_j with the swap's removed edges taken out, minus the loss of S_j, which the run logged. It is measured at every j from 0 to min(k − 1, 30), and at every fifth j after that, up to k − 1. Training prompts, about 1,070 scorings, about 75 minutes.

**3. Why.**
Unknown now whether each edge's value switches off at one identifiable earlier swap, or wears away over many. If one swap does it, the header can name the swap instead of saying "took over".

**4. What is affected.**
The draft's header and finding 4's caption.

**5. Conclusion.**
For each reversal, the *fall* is its removal cost at the start minus its cost just before it was kept. The *largest step* is the biggest drop between consecutive measured points, which spans one swap up to swap 30 and five swaps after that.
- **If** for at least two thirds of the 31 the largest step carries at least half of the fall → we claim each deleted edge was switched off by one identifiable earlier change, and the header names it.
- **If not**: a third or fewer → we claim the edges lost their value gradually, and the header says the circuit changed around them without naming a swap. In between → report the distribution and claim neither.
- Written in advance for the header's example: swap 19's removal (head 10.1 → output) switches off at swap 7, the step from S_6 to S_7, which removed head 10.7's edge to the output.

**6. If not done.**
The header's mechanism stays an inference from losses.

**Closed (2026-12-30, 03:37).** 30 of the 31 are sharp, and all 30 switch off at the same step,
S_6 to S_7: swap 7, which removed 10.7 → logits (with a8.h10 → a10.h6 query). The 31st (swap 21)
also drops most there but keeps falling. Swap 19 switches at swap 7, as written in advance. At
S_7, 29 of the 31 costs are below zero: removing each edge would then have helped. Summed cost:
3.04 at the start, 3.07 at S_6, −0.94 at S_7. The header can name the swap. That one swap
switched off edges with no path into head 10.7 raised thread T-014 (card E-009). Details in
`results/switch_off_seed0.json`.

---

## E-008 · After one of head 10.7's two lines is cut, is the other worth anything?

**Status:** closed 2026-12-30 03:37 · neither: seed 1 one step (98%); seed 2's fall spread over its first six swaps (largest 25%), nothing to take after swap 6
**Opened:** 2026-12-29
**From:** thread T-013

**1. Where we are.**
Seed 0 cut head 10.7's output line (10.7 → logits) at swap 7 and its input from name mover 9.9 (9.9 → 10.7 query) at swap 9; after the first cut the second was worth 0.029 against 0.998 at the start (E-006). Seed 1 cut the output at swap 3 and kept the input to the end. Seed 2 cut the input at swap 6 and, through swap 112, has kept the output.

**2. What we are doing.**
Run `src/edge_along_path.py`: for each seed's circuits S_j along its path, score the gain from removing one of the two edges, paired over the 1,000 training prompts with a standard error. Main series: seed 2's output edge along its whole path, and seed 1's input edge along its whole path; plus both edges before their cuts in seed 0, and the uncut edge before the cut in seeds 1 and 2. About 300 scorings, about 25 minutes.

**3. Why.**
Unknown now whether seed 2 kept 10.7 → logits because the input cut made it worthless, or because the search never took a large gain that was there. The draft's finding 6 is worded on the first; seed 2 so far contradicts its literal wording.

**4. What is affected.**
Finding 6 of the writeup, its claims-board line, and Test 11's reading for seed 2.

**5. Conclusion.**
- **If** in seed 2 the gain from removing 10.7 → logits falls most at the step from S_5 to S_6 (at least half its fall) and stays at or below 0.10 from S_6 on, **and** in seed 1 the gain from removing 9.9 → 10.7 query falls most from S_2 to S_3 and stays at or below 0.10 after → we claim that in all three seeds head 10.7 was cut off within the first 10 swaps from whichever end came first, and the other line was left in place because it no longer mattered. Finding 6 is reworded to that.
- **If not**: if the seed 2 gain is 0.5 or more at any point after S_6 → seed 2 left a large gain untaken; finding 6 holds for seeds 0 and 1 only, and seed 2 is reported as the exception. Otherwise → report the series and claim neither.

**6. If not done.**
Finding 6 rests on two seeds and a contradiction from the third, with an untested explanation.

**Closed (2026-12-30, 03:37).** Neither branch. Seed 1 fits the claim: removing 9.9 → 10.7 query
was worth 0.905 before swap 3 and −0.059 after it (98% of the fall in that step), and stays below
zero. Seed 2 does not: removing 10.7 → logits was worth 1.229 at the start and fell at each of
its first six swaps (1.019, 0.811, 0.678, 0.542, 0.322, −0.025). The input cut at swap 6 is the
largest step but 25% of the fall. After swap 6 the gain stays within ±0.03 until about swap 140,
then turns to −0.12 to −0.20 (the edge does work late in seed 2). Seed 2 left no large gain
untaken. Finding 6 is worded on the series, not on the claim. Details in
`results/edge_along_path.json`.

---

## E-009 · Is each reversal in what the swap does to the logit difference, or in the loss?

**Status:** closed 2026-12-30 03:56 · loss: 90% of the summed swing reproduced by each swap's start effect at the kept circuit (61% the other order, 76% averaged)
**Opened:** 2026-12-30
**From:** thread T-014

**1. Where we are.**
In seed 0, one swap (swap 7, removing 10.7 → logits) switched off 30 of the 31 removal-driven
reversals at once, including edges with no path into head 10.7 (E-007).

**2. What we are doing.**
Run `src/loss_or_model.py`: for each of the 81 strict reversals of the three seeds, score the
start S0, the start with the swap applied, the circuit it was accepted on (K) and K with the swap
applied, keeping each prompt's logit difference. Split each reversal's swing (gain where kept
minus effect at the start) into the part reproduced by moving the start's own per-prompt effect
to K (the loss part) and the rest (the model part). Training prompts, about 250 scorings, about
15 minutes.

**3. Why.**
The loss is |circuit's logit difference − full model's|, averaged over prompts. A swap that does
the same thing to every prompt's logit difference in both places can still help in one and hurt
in the other, if the circuit was below the full model's value in one and above it in the other.
Unknown now whether the reversals we count are that, or a change in what the swap does.

**4. What is affected.**
The header's mechanism, the wording of findings 2 to 4 (what a reversal is), the claims-board
line on the paper's epistasis claim, the limits, and the post.

**5. Conclusion.**
Pooled over the 81, the loss share is the summed loss parts over the summed swings.
- **If** the loss share is two thirds or more → we claim most of the reversal comes from where
  the circuit sits relative to the full model's logit difference: the swap does about the same
  thing to the output in both places, and the absolute value in the loss turns help into harm.
  The page says the epistasis it measured is mostly in the loss.
- **If not**: a third or less → we claim the swap's effect on the logit difference itself
  changed, so the reversals are in how the circuit computes. In between → report both parts per
  seed and for removal- and addition-driven reversals, and claim neither.
The other order of the split and the average of both orders are reported beside it.

**6. If not done.**
The page would say an edge became useless when it may only have stopped being penalised, and
the first reviewer to look at the loss would say so.

**Closed (2026-12-30, 03:56).** The loss branch. Pooled over the 81 strict reversals, moving
each swap's start effect to where it was kept reproduces 90% of the swing (seeds 0, 1, 2: 86%,
90%, 99%); the other order gives 61%, the average 76%. The starting circuit is below the full
model's logit difference on 91% of prompts, every reversed swap lowers the logit difference
there, and every one was kept on a circuit sitting near the full model's value (41–56% of
prompts above). We claim most of the reversal comes from where the circuit sits relative to the
full model's logit difference; for about half of the reversals (43 of 81) the swap still does
much the same thing where kept. The addition-driven reversals (7% of the swing) are not clearly
either. Details in `NOTEBOOK.md` (E-009) and `results/loss_or_model.json`.

---

## E-010 · Measured once at the start, does what a swap does to each prompt predict its gain where it was kept?

**Status:** closed 2026-12-31 21:59 · fails: C 0.26 [0.00, 0.48] on the 80 swaps 60 or more in (A 0.04); 0.65 on the first 60 (A 0.32)
**Opened:** 2026-12-31 21:30
**From:** thread T-015 · time-boxed: one run of about 30 minutes, then the card closes either way

**1. Where we are.**
For the 81 strict reversals, moving each swap's own per-prompt effect from the start to the
circuit where it was kept reproduces 90% of the summed swing (61% the other order) (E-009).
The paper's statistic, the rank correlation between a swap's gain at the start and its gain
where kept, is 0.10, 0.10 and −0.17 in our three seeds for swaps 60 or more in.

**2. What we are doing.**
Run `src/signed_ranking.py`: for all 197 replayable swaps of the three seeds, score the start
S0, S0 with the swap, the circuit it was kept on (K) and K with the swap, keeping each
prompt's logit difference. Report three Spearman correlations across swaps, pooled over the
seeds, for all swaps and for swaps 60 or more in, with bootstrap intervals:
- **A**, the paper's: gain at the start against gain where kept;
- **B**, signed: the swap's mean change in logit difference at the start against where kept;
- **C**, rank once and score at the end: the gain the start's per-prompt effect would give at
  K (K's own logit differences, the start's effect added) against the gain where kept.

**3. Why.**
The paper concludes that edges have no context-free values, so a ranking computed once can't
be trusted. If C stays high where A falls, a ranking on what the swap does to the logit
difference, with the absolute value applied at the circuit's current position, would hold up.
Unknown now, because E-009 measured only the reversals, and summed swings, not rankings.

**4. What is affected.**
The page's limits line ("the rest may be real dependence"), thread T-015, and what the writeup
can say about attribution. No earlier number changes: this reads the same runs and adds scorings.

**5. Conclusion.**
On the swaps 60 or more in, pooled:
- **If** C is 0.7 or more → we claim that on GPT-2 IOI, what a swap does to each prompt's
  logit difference, measured once at the start, predicts its gain 60 or more swaps later at
  that correlation, against A for the paper's statistic on the same swaps. Ranking once holds
  up if the ranking is on the signed effect and the score is applied at the end.
- **If not**: C is 0.4 or less → we claim the per-prompt effects themselves change along
  the search, so ranking once fails on GPT-2 even with the score applied at the end, and the
  paper's conclusion about attribution stands beyond the loss. Between 0.4 and 0.7, report A,
  B and C with their intervals, and claim neither.

**6. If not done.**
The writeup's most useful implication (rank on the signed quantity) stays an untested guess,
and the page can only say what the paper got wrong, not what would work.

**Closed (2026-12-31, 21:59).** The "fails" branch. On the 80 swaps 60 or more in, the start's
per-prompt effect scored at the circuit where each swap was kept correlates with the real gain
at 0.26 (bootstrap 95% interval 0.00 to 0.48), against 0.04 for the paper's statistic on the same
swaps; the mean signed effect keeps its order better (0.59). On the 117 earlier swaps the same
numbers are 0.65, 0.32 and 0.71. We claim that a ranking made once does not hold up late in the
search on GPT-2, even on the signed effect: the per-prompt effects themselves change (median
correlation across prompts 0.78 early, 0.52 late). The interval reaches into the middle zone,
so the claim rests on the point estimate. Details in `NOTEBOOK.md` (E-010) and
`results/signed_ranking.json`.
