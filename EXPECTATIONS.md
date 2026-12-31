# Expectations

For each test: what we want from it, what we expect and why, and what would surprise us.
Written before the result is known. Entries are never edited afterwards; the outcome is added
below each one, dated, so the writeup can compare what we expected with what happened.

The SHA-256 of this file as first written is recorded in `results/events.jsonl`.

---

## What we want from this check overall

*Written 2026-12-29, 11:40. The run was at generation ~125 of 800: only training-loss values
had been seen, no replay or held-out numbers.*

- **To understand epistatic circuits firsthand** (the reason the paper was picked): what it
  looks like when an edge's value depends on the rest of the circuit, measured on a model we
  can run ourselves.
- **To test how general the paper's claim is.** It says edges have no context-free value, as
  "a property of the landscape", from one model at one budget. A second model is the
  cheapest test of that.
- **A writeup and a post today**, with every number traceable to a file.
- **Reusable tooling.** The fast scorer and the search should carry over to Qwen-2.5-0.5B
  (thread T-002) and, if it proves feasible, to NDIF (thread T-001).

---

## Test 1 · The fast scorer equals MIB's scorer

**Want:** permission to use a scorer about 30 times faster than MIB's, without changing what is measured.
**Expected:** agreement prompt by prompt to within 1e-3, since the computation is the same algebra
rearranged; small float differences only.
**Would surprise us:** any circuit with a gap above 1e-3, which would mean a misread of how MIB
builds a component's input.

**Outcome (2026-12-29, 10:38, already in at the time of writing):** max gap 3.0e-5 over 10
circuits on 200 prompts, and 4.8e-5 on the Apple GPU. Met.

---

## Test 2 · Our warm start matches MIB's

**Want:** to know our starting circuit is the paper's starting point, so differences later are not
differences in where we began.
**Expected:** held-out faithfulness of the top-162 EAP-IG circuit close to the paper's 0.53
(its Table 6, GPT-2 IOI at 0.5%), say 0.45–0.60. We used MIB's own settings, and EAP-IG is
deterministic given the data, so only package versions and float order should differ.
**Would surprise us:** below 0.40 or above 0.70. That would mean our pipeline differs from MIB's,
and the comparison with the paper would need that difference explained first.

**Outcome (2026-12-29, 15:10):** 0.525 on the 1,000 held-out prompts (146 of the 162 edges
active after pruning). Inside the expected range and next to the paper's 0.53. Met.

---

## Test 3 · The search reproduces (the card's gate)

**Want:** evidence that we are running the paper's search, not something like it.
**Expected:** held-out faithfulness of the final circuit at or above 0.85, most likely about 0.9,
against the paper's 0.92 (range 0.90–0.94 over three seeds, its Table 5). We follow
Algorithm 1 and Table 2 exactly, and the training loss fell from 2.75 to 1.26 in 125
generations.
**Would surprise us:** below 0.85. If so, the card closes as "search not reproduced" and no
epistasis claim is made.

**Outcome (2026-12-29, 15:10):** 0.911 on the 1,000 held-out prompts (159 active edges), against
the paper's 0.90–0.94. The gate is passed. Training loss went from 2.750 to 1.052 over 800
generations, with 233 swaps accepted and 3,994 circuits scored. The final circuit shares 88 of
its 162 edges with the starting one. Met.

---

## Test 4 · The replay: swaps that help late, hurt at the start (the card's question)

**Want:** the number the card is about: the share of accepted swaps that make the starting circuit
worse by more than two standard errors, when replayed there.
**Expected:** some epistasis. Our best guess is a share between 5% and 20%, centred near 10%,
against the paper's 14% in Qwen (24 of 167). Reasons:
- The circuits are about the same size (162 edges here; the paper's Qwen circuit has 179
  nominal, 128 unpruned).
- GPT-2's IOI circuit is known to contain backup name-mover heads that take over when the
  main ones are removed (Wang et al. 2022). That is context-dependence by design.
- Against: at 0.5% the circuit holds more of GPT-2's IOI machinery than 0.1% does of
  Qwen's, which could make edges behave more independently.

As a forecast over the card's three branches: "holds" (10% or more) about 50%, "between" (3–10%)
about 40%, "near additive" about 10%.
We also expect about a third of accepted swaps to be replayable on the start (Qwen: 167 of 486).
**Would surprise us:** under 3% strict reversals (near additive), or over 30%.

**Outcome (2026-12-29, 15:10):** 76 of the 233 accepted swaps were replayable (33%, as
expected). Of those 76, **36 (47%) made the starting circuit worse by more than two standard
errors**, and 38 (50%) made it worse at all. Of the rest, 32 changed by more than a factor of
two and 6 stayed within a factor of two. The card's branch is "holds", but the share is above the
30% we said would surprise us, and more than three times the paper's 14%. The replayable swaps
account for 86% of the search's loss reduction (paper: about half). Recorded before any further
look at the individual swaps.

---

## Test 5 · How well a swap's effect at the start predicts its effect where it was accepted, by distance

**Want:** whether the dependence on context grows with how far the search has moved.
**Expected:** a rank correlation near 0.9 for the first 15 swaps, falling to between 0.3 and 0.6
beyond 60 swaps (Qwen: 0.95 falling to 0.28).
**Would surprise us:** no fall at all (0.8 or more beyond 60), which together with few reversals
would be the card's "near additive" branch.

**Outcome (2026-12-29, 15:10):** not as expected at the near end. The rank correlation is
0.46 (95% CI −0.13 to 0.91, n = 14) for the first 15 swaps, against an expected ~0.9 and the
paper's 0.95. Beyond 60 swaps it is 0.10 (CI −0.27 to 0.46, n = 34), below the expected
0.3–0.6. The middle bins are 0.31 (n = 13), 0.66 (n = 6) and −0.40 (n = 9). So there is no
clean fall with distance: the agreement is already low near the start. The bins are small and
every interval is wide. (Some bootstrap resamples drew constant values and were skipped, which
is the source of a ConstantInputWarning in the log.)

---

## Test 6 · Consecutive swaps are nearly additive

**Want:** whether the landscape is smooth locally, which is why a one-swap-at-a-time search
works at all.
**Expected:** a rank correlation of about 0.9 between a swap's effect before and after the
previous swap (Qwen: 0.92), with roughly a tenth of pairs changing sign (Qwen: 11%).
**Would surprise us:** below 0.7, which would mean the search succeeds despite a rough local
landscape.

**Outcome (2026-12-29, 15:10):** rank correlation 0.80 (95% CI 0.71–0.89) over 228
non-overlapping consecutive pairs, and 22 pairs (9.6%) where the later swap hurts if applied
first. The share that flips is as expected; the correlation is lower than the expected ~0.9
and the paper's 0.92, but above the 0.7 line we set for a surprise. Partly met.

---

## Test 7 · Where the reversed swaps' cost sits (card E-002, thread T-006)

*Written 2026-12-29, 15:27, after E-001's results and before any of these circuits were scored.*

**Want:** to know whether the notebook's explanation of the 47% is right before it goes into the
writeup.
**Expected:** removal-driven for most of the 36, roughly 25–32. Reasons:
- 8 are removal-driven by construction (no added edge is active at the start).
- The reversed swaps' gains where kept were tiny (median 0.0027), which is what a nearly free
  removal plus a small addition would produce.
- The swap removes a uniformly drawn edge, so it is as likely to hit a load-bearing edge of the
  starting circuit as any other.
We also expect most of those removals to have been nearly free where kept (under a tenth of the
start cost). As a forecast over the card's branches: the claim about 55%, neither about 35%,
withdrawn about 10%.
**Would surprise us:** 12 or fewer removal-driven; or removals that cost the kept-in circuit
about as much as the start, which would mean the search accepted the swaps because the added
edges more than paid for a costly removal.

**Outcome (2026-12-29, 15:38):** 31 of the 36 reversals are removal-driven (forecast 25–32),
and all 31 of those removals cost the start by more than two standard errors. All 31 were
nearly free where kept. Met, with one thing we did not anticipate: 9 of the 31 removals
*improved* the kept-in circuit by more than two standard errors, so there the edge had become
a slight liability, not just unneeded. 21 were within two standard errors of zero and 1 cost
very little (0.0001). The other 5 reversals are addition-driven: in 4 of them the removed edge
was not active at the start at all. The card's branch is the claim.

---

## Test 8 · Removal versus addition across all accepted swaps (card E-003, thread T-008)

*Written 2026-12-29, 15:39, after E-002's results and before any of these circuits were scored.*

**Want:** to know whether "the search deletes edges the circuit no longer needs" describes the
search as a whole, or only the swaps that reversed.
**Expected:** a split, with removals carrying roughly 35–60% of the total gain. Reasons:
- E-002's 36 were selected for hurting the start, which picks out swaps whose removal matters.
- Half of all proposals add an edge chosen by attribution score, not at random, so additions
  should help more often than E-002's 36 suggest.
- The number of active edges rose from 146 at the start to 159 at the end, so the search did
  connect more edges than it disconnected, which pure deletion would not do.
- Against: removals are drawn uniformly, and a search that keeps any small improvement can
  profit from many small deletions.
As a forecast over the card's branches: deletion (two thirds or more) about 25%, neither about
55%, additions (a third or less) about 20%.
**Would surprise us:** removals carrying 80% or more, or under 20%.

**Outcome (2026-12-29, 16:08):** removals carry **81%** of the total gain (1.372 of 1.698),
additions 17%, and the interaction between them 2.5%. That is above the 80% we said would
surprise us, and on the deletion branch we gave about 25%. The total is concentrated in time:
- the first 10 swaps hold 71% of all gain, and 99% of theirs comes from removals (one swap, the
  7th, is 0.555 of the 1.698 on its own);
- swaps 26–50 split about evenly;
- from swap 51 on (14% of the gain), removals contribute nothing net and the additions carry
  all of it.
Counting only swaps that gained at least 0.001, 69 of 118 are addition-driven and 47 are
deletion-driven. So the reasons we gave for expecting a split (attribution-guided additions,
active edges rising from 146 to 159) describe the search after its first 25 swaps; the total is
set by the deletions before that.

---

## Test 9 · The sign of the early-deleted edges' scores (card E-004, thread T-009)

*Written 2026-12-29, 16:16, after E-003 and before any score signs were looked at, including
those of the starting circuit as a whole.*

**Want:** a reason for the early deletions that a reader can check from published scores.
**Expected:** the claim, more likely than not. In IOI, GPT-2 has negative name-mover heads that
push against the correct name (Wang et al. 2022). Their edges would score strongly negative and
be selected by absolute score. A circuit that keeps them without all the heads they work against
could easily be less faithful. Our guess is that 50–80% of early-deleted edges are negative,
against 20–35% in the starting circuit. Forecast: claim about 50%, in between about 30%,
withdrawn about 20%.
**Would surprise us:** early-deleted edges *less* often negative than the starting edges.

**Outcome (2026-12-29, 16:17):** in between. 17 of the 30 early-deleted edges (57%) have
negative scores, against 63 of the 162 starting edges (39%). That is a ratio of 1.46, short of
the card's 2. The starting circuit holds more negative edges than we guessed (39% against
20–35%).

Seen after the fact, and so not part of this test: the largest deletions are the negative ones.
- All 8 edges removed in swaps 1–6 have negative scores.
- Swap 7, a third of the search's whole gain on its own, removed the edge from attention head
  10.7 to the logits. Its score is −0.170, the second largest in size in the circuit, and it
  never came back.
- Among single-edge deletions, 73% of the removal gain comes from negative-score edges.
These are written up as predictions for seeds 1 and 2 (Test 11), before those runs exist.

---

## Test 10 · Seeds 1 and 2: the reversal share (card E-005, thread T-007)

*Written 2026-12-29, 16:18, before seeds 1 and 2 were started.*

**Want:** to know whether 47% is GPT-2's or seed 0's.
**Expected:** both seeds pass the gate (the paper's three seeds gave 0.90–0.94). The search
removes edges at random and accepts any small gain, so which edges go early, and so which swaps
are replayable, varies by seed. But the mechanism E-002 found should recur: edges the start
relies on, deleted once the circuit no longer needs them. Our guess is 25–55% per seed and a
pooled share of 30–50%. Forecast: claim about 60%, pooled below 30% about 30%, a seed under 10%
about 10%.
**Would surprise us:** a seed under 10%, or a seed failing the gate.

**Outcome, seed 1 (2026-12-29, 21:48):** passes the gate. 23 of 54 replayable swaps strictly
reversed, 42.6%, inside the 25–55% guess (seed 0: 36 of 76, 47.4%). Pooled over seeds 0 and 1:
59 of 130, 45.4%. No surprise so far.
**Outcome, seed 2 (2026-12-30, 03:37):** passes the gate (held-out faithfulness 0.525 → 0.925).
22 of 67 replayable swaps strictly reversed, 32.8%, inside the 25–55% guess. Pooled over the
three seeds: 81 of 197, 41.1%, inside the 30–50% guess. Every seed is above 10% and the pooled
share is above 30%, so E-005 closes on its claim branch, which we gave about 60%. Neither
surprise happened.

---

## Test 11 · Seeds 1 and 2: the early deletions are negative-score edges (thread T-010)

*Written 2026-12-29, 16:18, before seeds 1 and 2 were started. This states as predictions what
E-004 saw in seed 0 only after the fact.*

**Predictions,** for each of seeds 1 and 2:
1. The edge from head 10.7 to the logits is deleted within the first 25 accepted swaps and is
   not in the final circuit.
2. Among the first 25 accepted swaps, the deletion-driven swaps that gained at least 0.001:
   at least two thirds of their summed removal effect comes from swaps whose removed edges all
   have negative scores.
3. Removals carry at least two thirds of the gain of the first 25 swaps (E-003's pattern).

**Why we expect them:** each child removes a uniformly drawn edge, so over the first hundred or
so generations nearly every starting edge is proposed for removal at least once. A removal worth
0.55 of loss, as 10.7 → logits was in seed 0, should be accepted whenever it is proposed, from
any seed.
**Would surprise us:** 10.7 → logits surviving into either final circuit.
**Reading:** if 1–3 hold in both seeds, the by-size reading of E-004 becomes a result. If 1
fails in either seed, seed 0's single largest gain was luck of the draw.

**Outcome, seed 1 (2026-12-29, 21:48):** all three hold.
1. 10.7 → logits deleted at swap 3, alone, gain 1.093; not in the final circuit.
2. 14 deletion-driven swaps in the first 25 with gain ≥ 0.001; all-negative swaps carry 91% of
   their summed removal effect (1.305). Swap 3 alone is 1.093 of it; without swap 3 the share is
   45%.
3. Removals carry 95% of the first 25 swaps' gain (1.321 of 1.394).

Found while scoring: prediction 2 as worded gives 42% on seed 0, so seed 0 itself would have
failed it. Seed 0's swap 7 removed 10.7 → logits together with a8.h10 → a10.h6 query (score
+0.006), so it does not count as all-negative. The prediction was meant to restate seed 0 and was
not computed on seed 0 before it was written. Prediction 2 therefore carries little weight beyond
prediction 1. The wording is left as written.
**Outcome, seed 2 (interim, 2026-12-29, 22:19):** prediction 1 fails on its first half. In the
partial file at generation 75, 47 swaps had been accepted and none removed 10.7 → logits, so it
was not deleted within the first 25. Whether it survives into the final circuit, and predictions
2 and 3, wait for the run. By the reading written above, seed 0's largest gain was in part luck of
the draw. What seed 2 removed instead, at swap 6 (gain 0.382), is a9.h9 → a10.h7 query: the cut
into 10.7's input that E-006 found worth 0.998 at seed 0's start. That it stands in for the
output cut is untested (thread T-013).
**Outcome, seed 2 (2026-12-30, 03:37):** prediction 1 fails on both halves, and what we said
would surprise us happened: 10.7 → logits was never removed and is in seed 2's final circuit.
Predictions 2 and 3 hold: the all-negative swaps carry 81% of the 17 deletion-driven swaps'
summed removal effect (1.290), and removals carry 89% of the first 25 swaps' gain (1.286 of
1.448). By the reading written above, seed 0's single largest gain was in part luck of the
draw: two seeds of three took it, one never did. Why seed 2 never did is E-008's question
(Test 14): after its swap 6, removing the edge was worth nothing.
*Scored since 2026-12-30 by `src/score_test11.py` (results/test11.json), which reproduces every number above; until then it was an inline script.*

---

## Test 12 · Near-start agreement on either side of swap 7 (card E-006, thread T-011)

*Written 2026-12-29, 16:30, before the split was computed.*

**Want:** to explain the draft's finding 7 or confirm it as a real difference.
**Expected:** unclear. Swaps 1–6 were large deletions of their own (swap 1 alone gained 0.17), so
the circuit changed even before swap 7, which argues against a clean "high before, low after".
With 7 points a side, in-between is the likeliest outcome. Forecast: the claim about 30%, low
before swap 7 about 25%, in between about 45%.
**Would surprise us:** swaps 8–15 agreeing more than swaps 1–7.

**Outcome (2026-12-29, 16:30):** the claim, which we gave about 30%. Swaps 1–7 agree at
0.96 (n = 7), the paper's 0.95; swaps 8–15 agree at −0.04 (n = 7). Neither surprise happened.
Seen in the rows: swap 9, which cuts name-mover head 9.9's line into head 10.7's query, would
have gained 1.00 on the starting circuit. Made right after swap 7 had cut 10.7's line to the
output, it gained 0.03.

---

## Test 13 · When each reversed deletion switched off (card E-007, thread T-012)

*Written 2026-12-29, 16:30, before any of these circuits were scored; the run starts after
the seeds.*

**Want:** a measured mechanism for the header, in place of "took over".
**Expected:** sharp switches for most, because the search's big changes are few and early
(swaps 1–10 hold 71% of the gain) and each removes edges with direct lines to the output. We
expect many switch-offs to sit in swaps 1–10, and swap 7 to be the most common single one.
Forecast: the claim about 45%, gradual about 20%, in between about 35%. For swap 19 switching at
swap 7: about 50%.
**Would surprise us:** a cost that rises along the path before falling, or a reversal whose
cost had not fallen at all just before it was kept (E-002 says it had).

**Outcome (2026-12-30, 03:37):** the claim, more strongly than expected. 30 of the 31
removal-driven reversals are sharp, and all 30 switch off at the same step, from S_6 to S_7:
swap 7, which removed head 10.7's edge to the output. The 31st (swap 21) also drops most at that
step but keeps falling after it. Swap 19 switches at swap 7 (its cost goes 0.384 → −0.122), as
forecast at about 50%. We expected swap 7 to be the most common step, not the only one.
Seen in the rows: at S_7, 29 of the 31 costs are negative, so right after swap 7 removing each of
these edges would have improved the circuit. Their summed cost is 3.04 at the start, 3.07 at
S_6 and −0.94 at S_7. The 31 swaps removed 37 edges, in layers 0 to 10. In S_6, 24 of them
have a path into head 10.7 and 13 do not, and 10.7 still had three other outgoing edges (into
11.6's and 11.10's queries and MLP 10). (An earlier draft of this paragraph, written before
checking, said most had no path through 10.7. That was wrong.)
Surprises: no cost rose much before falling (the largest rise above its starting value before
swap 7 is 0.052, for swap 17); some costs rose after swap 7, from below zero back towards zero.
Every reversal's cost had fallen before it was kept. Neither surprise happened.
That one swap also switched off edges with no path into the head it cut is what raised Test 15.

---

## Test 15 · Is the reversal in the swap's effect on the logit difference, or in the loss? (card E-009, thread T-014)

*Written 2026-12-30, 03:40, before any of these circuits were scored, and after seeing E-007's
result above.*

**Want:** to know whether a reversed swap does something different to the model's output where
it was kept than at the start, or does the same thing and only the loss judges it differently.
The loss is the mean over prompts of |circuit's logit difference − full model's|. A change that
moves every prompt's logit difference by the same amount at the start and later can still help
in one place and hurt in the other, if the circuit was below the full model's value at the start
and above it later. That would be epistasis in the loss, not in how the model computes.
**Expected:** mostly in the loss for seed 0. E-007 found one swap switched off 30 deletions.
That swap cut only head 10.7's edge to the output, so it changes what reaches the output and
nothing upstream of it. For the 13 removed edges with no path into 10.7, the cut cannot change
what removing them does to the logit difference, apart from the final layer norm. A change in
where the circuit sits relative to the full model's logit difference can switch them off; it
switches every edge at once, which is what E-007 saw. Less sure for seeds 1 and 2 and for the addition-driven
reversals. Forecast, pooled over the 81 strict reversals of the three seeds: the loss branch
(two thirds or more of the summed swing reproduced by the start's own effect) about 55%; in
between about 35%; the model branch (a third or less) about 10%.
**Would surprise us:** the model branch; or the start's effect reproducing less than a third of
seed 0's swing.

**Outcome (2026-12-30, 03:56):** the loss branch, which we gave about 55%. Moving each swap's
start effect to the circuit where it was kept reproduces 90% of the summed swing over the 81
(86%, 90% and 99% for seeds 0, 1 and 2). Measured the other way round (the kept effect moved to
the start), the loss part is 61%; the average of both orders is 76%. Per reversal, the median
loss part is 95%, and 72 of the 81 are at two thirds or more. The 19 addition-driven reversals,
7% of the swing, are not clearly either: 87% one way, −2% the other.
Seen alongside: the starting circuit's logit difference is below the full model's on 91% of
prompts (mean gap −2.38). Every one of the 81 swaps lowers it at the start. Every one was kept on
a circuit that sat near the full model's value: 41% to 56% of prompts above it, mean gap −0.36 to
+0.35. The jump comes at one early swap in each seed: seed 0 from 15% above at S_6 to 56% at
S_7, seed 1 from 11% at S_2 to 46% at S_3, seed 2 from 19% at S_5 to 50% at S_6.
The swaps do not always do the same thing in both places: 25 of the 81 lower the logit
difference at the start but not where kept. 10 of those change it by less than a fifth of their
starting change, and 15 raise it. (Corrected at 04:02: first written, from a glance at the log,
as "most of them because their effect shrank to about zero"; counted, it is 10 of 25.) For 43 of the 81, the kept effect would still cost the start more than half of what the
start effect did; for those the swap still does much the same thing, and only the loss judges
it differently.
Neither surprise happened.

---

## Test 14 · After one of head 10.7's lines is cut, the other is worth little (card E-008, thread T-013)

*Written 2026-12-29, 23:18, before any of these circuits were scored. Seed 2's run is not
finished: its last 300 or so generations were not yet run when this was written.*

**Want:** to word finding 6 for all three seeds, or to know it only holds for two.
**Expected:** the claim. In seed 0 the input cut went from 0.998 to 0.029 once the output was
cut (E-006). Seeds 1 and 2 each kept the uncut line for over a hundred swaps; a removal worth
anything like 1.0 would almost surely have been proposed and accepted in that time (each child
proposes a removal, about 5 children a generation). Swaps 1 and 2 of seed 2 also cut 9.9's lines
into heads 11.2 and 10.2, so the output edge may already lose some value before swap 6, which
could move the largest step earlier. Forecast: the claim about 65%, the seed 2 gain 0.5 or more
after S_6 about 10%, in between about 25%.
**Would surprise us:** seed 2's 10.7 → logits worth 0.5 or more after swap 6, or either uncut
line worth more after the cut than before it.

**Outcome (2026-12-30, 03:37):** in between, which we gave about 25%. Card E-008's rule gives
"neither". Seed 1 behaves as predicted: removing 9.9 → 10.7 query was worth 0.905 just before
swap 3 cut 10.7's output and −0.059 just after; that one step carries 98% of the fall, and the
gain stays below zero to the end (largest after the cut −0.014). Seed 2 does not have a single
step. Removing 10.7 → logits was worth 1.229 at the start and fell at each of seed 2's first six
swaps: 1.019, 0.811, 0.678, 0.542, 0.322, then −0.025 at S_6. The input cut at swap 6 is the
largest step (0.347), but only 25% of the total fall, against the half the claim needed. Swaps 1,
2, 3 and 6 all cut a name mover's line into a query (9.9 → 11.2, 9.9 → 10.2, 9.6 → 10.7,
9.9 → 10.7). From S_6 on the gain stays within ±0.03 until about swap 140 (largest 0.013, at
S_29). After about swap 145 it falls to between −0.12 and −0.20: removing the edge would then cost
the circuit, so late in seed 2 the edge does work.
Neither surprise happened. Seed 2 left no large gain untaken: after S_6 there was nothing to take.
Not expected: the six-step fall, and the late turn to useful.

---

## Test 16 · Does a ranking measured once at the start hold up, on the signed effect? (card E-010, thread T-015)

*Written 2026-12-31, 21:30, before any of these circuits were scored, after E-009.*

**Want:** to know whether connections can be ranked once after all, if the ranking is on what a
swap does to each prompt's logit difference and the loss's absolute value is applied at the
circuit's current position, instead of on the loss gain the paper ranks by.
**Expected:** C clearly above A, but not at 0.7. E-009 says the loss explains most of the
reversals' swing, and 25 of the 81 reversals lower the logit difference at the start but not
where kept. Late in the search additions carry all the gain, and an added edge does nothing
when its downstream path is missing, which is more likely at the start than at K. Those are
real changes in the effect, and the loss cannot explain them. Forecast for C on the swaps
60 or more in: 0.7 or more about 25%, between 0.4 and 0.7 about 45%, 0.4 or less about 30%.
B above A with about 80% confidence.
**Would surprise us:** C below A, or B above 0.9.

**Outcome (2026-12-31, 21:59):** the "fails" branch, which we gave about 30%; we had put the
middle zone most likely. On the 80 swaps 60 or more in: C 0.26 (bootstrap 95% interval 0.00 to
0.48), A 0.04, B 0.59. (C: the start's per-prompt effect scored on the circuit where the swap was kept,
against the gain there; A: the paper's statistic, gain at the start against gain where kept; B: the
mean change in logit difference at the start against where kept; all Spearman correlations across
swaps.) On the 117 earlier swaps: C 0.65, A 0.32, B 0.71. B is above A, as
expected. The reason we gave did not hold up: only 7 of the 80 late swaps change nothing at the
start, carrying 2% of the gain, and without them C is 0.31. The per-prompt effects change late
in the search (median correlation across prompts 0.52, against 0.78 early). Neither surprise
happened.
