# Notebook

What happened, in order, with what was decided and why. Observations, interpretations and
conclusions are kept apart. Machine-readable versions: `results/events.jsonl` (timestamped
events) and `results/metadata.json` (environment, versions, revisions, file fingerprints,
checks, runs; rebuild with `python src/collect_metadata.py`).

## 29 December 2026

### The question (09:28–09:35)

Picked from Scout's "Papers funded by NSF" source: *Evolutionary Search for Epistatic
Circuits in LLMs* (arXiv 2612.35760, published 21 December 2026). No code or circuits were
released.

What the paper claims, in its own numbers:
- A search that swaps one edge at a time (AES) refines attribution circuits. On Qwen-2.5-0.5B
  IOI at 0.1% of edges, held-out faithfulness rises from 0.33 to 0.76–0.87.
- Epistasis: replayed on the starting circuit, 44 of 167 replayable accepted swaps make it
  worse (24 by more than two standard errors). The rank correlation between a swap's effect at
  the start and where it was accepted falls from 0.95 (first 15 swaps) to 0.28 (more than 60 in).
- Consecutive swaps are nearly additive (rank correlation 0.92).
- All of the epistasis analysis is on that one model and budget. For GPT-2 IOI at 0.5% it
  reports only faithfulness: 0.53 (EAP-IG) to 0.90–0.94 (AES).

Card E-001 asks whether GPT-2 shows the same epistasis at 0.5%, with both outcomes and a
reproduction gate (held-out faithfulness at least 0.85) written before the run. See
`CARD.md`.

Asked the same morning: can this run on several models through NDIF ("inkling" turned out to
mean Thinking Machines' Inkling-2-Mini, served warm on NDIF along with GPT-2 and
Llama-3.1-8B). Kept as threads T-001 to T-003 in `threads.md` so the card stays the only
open work.

### Getting the benchmark's code to run (09:41–10:26)

- MIB's circuit code (`MIB-circuit-track` b759df3, `EAP-IG` 7af394a) needs TransformerLens's
  `HookedTransformer`, which TransformerLens 4.0 removed. Pinned 3.9.0.
- EAP-IG hard-codes `device='cuda'` in 18 places, so it cannot run on a Mac as published.
  Patched to the model's own device: `patches/vendor-eap-ig-device.patch`.
- The warm start uses MIB's own baseline settings for IOI: EAP-IG-inputs over 1,000
  training prompts, batch 20, 5 integration steps, patching. 1,500 s on the CPU.

### Scoring was too slow, so we wrote a faster, checked scorer (09:52–10:44)

Observed: MIB's `evaluate_graph` took 44–48 s for one circuit on 200 prompts on the CPU,
and even the full model took 34 s. The Mac was deep in swap at the time (14.2 of 15 GB swap,
12% RAM free; five idle multiprocessing workers from another project held about 8 GB). On the
Apple GPU the process grew to 11 GB. One run is 4,000 circuits on 1,000 prompts: more than a
week this way.

Interpretation: MIB's scorer rebuilds every edge of the model for every circuit, but a
162-edge circuit involves only about 30 components, and everything outside it carries the
counterfactual run's values, which never change.

What we built (`src/fast_eval.py`):
1. Cache the counterfactual run once.
2. For a circuit, compute only its components, from the cached inputs plus the differences
   their kept edges carry. A component with no kept incoming edge computes exactly what it
   did in the counterfactual run.
3. Compute only from the first position where a prompt differs from its counterfactual (the
   second name; position 9–15, mean 11.8, of a mean length of 17.4): before it, every
   component computes what it did in the counterfactual run, because attention only looks
   back. Prompts are batched by that position.

Check, before any use (`results/check_fast_eval.json`): on the same prompts, MIB's scorer
and ours agree prompt by prompt to within 3.0e-5 for the empty circuit, the full model, the
top 32 / 162 / 650 / 3,249 EAP-IG edges (20 to 3,196 active after pruning) and five single
mutations of the 162-edge circuit. The bar was 1e-3. Speed on 200 prompts: MIB 28 s, ours
0.84 s per 162-edge circuit.

The Apple GPU version also agreed (max gap 4.8e-5, `results/check_fast_eval_mps.json`)
but was slower (1.4 s), because a circuit is many small computations. The run uses the CPU.

### The run (from 10:46)

Seed 0, launched detached so it does not depend on the session: caching 1,000 training
prompts 101 s, one circuit 4.31 s, about 19 s a generation (5 children). Progress is
written every 25 generations to `results/run_seed0.partial.json`.

| generation | loss (start 2.750) | swaps accepted | circuits scored |
| --: | --: | --: | --: |
| 25 | 1.400 | 24 | 126 |
| 50 | 1.331 | 41 | 251 |
| 75 | 1.288 | 55 | 375 |
| 100 | 1.277 | 65 | 500 |
| 125 | 1.260 | 74 | 625 |
| 150 | 1.238 | 84 | 750 |
| 175 | 1.231 | 90 | 875 |
| 200 | 1.226 | 98 | 1000 |
| 225 | 1.217 | 104 | 1125 |
| 250 | 1.179 | 117 | 1249 |
| 275 | 1.175 | 125 | 1374 |
| 300 | 1.170 | 132 | 1498 |
| 325 | 1.164 | 140 | 1623 |
| 350 | 1.149 | 148 | 1748 |
| 375 | 1.143 | 153 | 1872 |
| 400 | 1.127 | 159 | 1997 |
| 425 | 1.117 | 166 | 2122 |
| 450 | 1.112 | 172 | 2247 |
| 475 | 1.108 | 176 | 2370 |
| 500 | 1.096 | 185 | 2495 |
| 525 | 1.093 | 189 | 2620 |
| 550 | 1.090 | 195 | 2745 |
| 575 | 1.085 | 201 | 2870 |
| 600 | 1.085 | 202 | 2994 |
| 625 | 1.085 | 206 | 3119 |
| 650 | 1.083 | 209 | 3244 |
| 675 | 1.077 | 211 | 3369 |
| 700 | 1.068 | 216 | 3494 |
| 725 | 1.066 | 220 | 3619 |
| 750 | 1.058 | 225 | 3744 |
| 775 | 1.055 | 230 | 3869 |
| 800 | 1.052 | 233 | 3994 |

Loss here is the paper's Eq. 8: the mean, over training prompts, of the gap between the
circuit's and the full model's logit difference. It says nothing about epistasis by itself;
that comes from the replay after the search.

### Results (15:07–15:13)

The search ended at 14:45 after 14,273 s. The replay took 1,174 s and the held-out scoring a
few minutes; `results/run_seed0.json` was complete at 15:07. The outcomes against what we
expected are under each test in `EXPECTATIONS.md`, written down before we looked further.

**Observed.**

- Held-out faithfulness (1,000 test prompts): starting circuit 0.525, final circuit 0.911. The
  paper reports 0.53 and 0.90–0.94. The gate (0.85) is passed.
- Training loss 2.750 → 1.052; 233 swaps accepted; 3,994 circuits scored, 8 of them cache hits.
  The final circuit keeps 88 of the starting circuit's 162 edges.
- A check on the replay itself: the first accepted swap (d = 0) has the same effect replayed
  on the start as when it was accepted (0.17367 both ways), as it must.
- 76 of the 233 accepted swaps can be applied to the starting circuit. Replayed there:
  - 36 (47%) make it worse by more than two standard errors;
  - 38 (50%) make it worse at all;
  - 32 change by more than a factor of two;
  - 6 stay within a factor of two.
  The paper's Qwen numbers are 24 of 167 (14%) strictly worse and 44 (26%) worse at all.
- The rank correlation between a swap's effect at the start and where it was accepted is 0.46
  for the first 15 swaps (n = 14), then 0.31, 0.66 and −0.40 in the next three bins, and 0.10
  beyond 60 swaps (n = 34). Every 95% interval is wide. The paper's Qwen numbers are 0.95 and
  0.28.
- Consecutive swaps: rank correlation 0.80 (0.71–0.89) over 228 pairs; 22 (9.6%) flip sign.
  The paper's Qwen numbers are 0.92 and 11%.

**A check we added after seeing the 47%** (`src/explain_reversals.py`, pruning only, no forward
passes; `results/reversal_wiring_seed0.json`). The paper's replay does not separate two reasons
a swap can hurt the start:

1. Wiring. Pruning drops edges that lie on no input-to-logits path, so the same swap can
   change the active circuit differently in the two places. An added edge may have no path to
   sit on at the start, and a removed edge may cut a path in one circuit and not the other.
2. Value. The swap adds and removes exactly the same active edges in both places, and still
   helps in one and hurts in the other.

Of the 76 replayable swaps, 30 change the active circuit identically at the start and where
they were accepted. **13 of those 30 are strict reversals: 17% of all 76 replayable swaps,
still above the card's 10% line once every wiring-explained reversal is set aside.** The other
23 strict reversals change the wiring differently. In 8 of them, no added edge is active at the
start.

The sizes are lopsided. Where they were accepted, the 36 reversed swaps improved the loss by a
median of 0.0027 (115 of all 233 accepted swaps improved it by less than 0.001). At the start
they worsen it by a median of 0.051, about 18 times as much. The largest is −0.37, from a swap
whose accepted gain was under 0.0001.

**Interpreted (not tested).** One explanation fits these sizes: the search removing an edge
that the evolved circuit no longer needed but the starting circuit still relied on. The swap removes a
uniformly drawn edge and keeps any improvement however small, so a nearly free removal late in
the search can be a costly one at the start. If that is right, the cost sits in the removed
edge, not the added one. This has not been checked; it is thread T-006. *(15:37: checked
in E-002, below. It holds, and in 9 of the 31 cases the edge had become a liability where the
swap was kept.)*

The lower correlation near the start (0.46 against the paper's 0.95) is not explained. *(16:30: explained in E-006, below.)* Within
the first 15 swaps, 11 of 14 have identical wiring at the start, and 2 of those 11 still reverse.

**Concluded.** The card closes on its "holds" branch. In GPT-2 small's IOI circuit at 0.5%,
36 of the 76 replayable swaps (47%) reverse; 13 of 76 (17%) do so with identical wiring. So
an edge's value depends on which other edges are present, as the paper found in Qwen, and
ranking edges once in a fixed circuit cannot be trusted at this budget.

Two limits stand next to that:

- This is one seed. The paper ran three seeds and reports its epistasis numbers pooled over
  them.
- Our share is three times the paper's, at a different model and budget, so the two numbers
  agree on direction, not size.

### E-002: where the reversed swaps' cost sits (15:26–15:37)

Card E-002, from thread T-006; Test 7 in `EXPECTATIONS.md` was written first.
`src/split_reversals.py` → `results/split_reversals_seed0.json` and its log. For each of the 36
strict reversals, four circuits were scored on the 1,000 training prompts: the swap's removal
alone and its addition alone, on the starting circuit and on the circuit where the swap was kept
(158 scorings, 23 cache hits, 10.5 minutes).

**Observed.**

- Check on the replay itself: each circuit where a swap was kept, rebuilt by replaying the
  accepted swaps from the start, has exactly the loss the run logged at that point (largest gap
  0.0). The starting circuit's loss is 2.7500, as in the run.
- Within a swap, the two parts add up: the swap's effect equals removal plus addition to within
  0.0006 on the starting circuit and 0.008 where kept.
- **31 of the 36 reversals are removal-driven.** Taking out the removed edges alone costs the
  starting circuit at least half of what the whole swap costs it, and in all 31 by more than two
  standard errors. Summed over the 36, the removals cost the start 3.04 of the 3.11 total; the
  additions cost 0.07.
- Where the swaps were kept, the same 31 removals were all nearly free (under a tenth of their
  cost at the start):
  - 21 were within two standard errors of zero;
  - 9 *improved* the kept-in circuit by more than two standard errors;
  - 1 cost it 0.0001.
- Where kept, 93% of these swaps' gain came from the removal. The added edges did little in
  either place: 20 of the 31 change the kept-in loss by less than 0.001.
- The other 5 reversals are addition-driven: the added edge hurts the start. In 4 of them the
  removed edge was not active at the start, so there was nothing to lose by removing it.
- Of the 13 reversals with identical wiring in E-001's split, 10 are removal-driven; 6 of those
  10 removals helped where kept.

**Interpreted.** These reversed swaps were deletions in practice. The search's swap keeps the
edge count fixed, so every deletion comes paired with an addition. Here the addition was usually
close to inert, and the gain came from removing an edge. The same edge carried a lot of the
starting circuit's behaviour. In the evolved circuit, other edges had taken over its work, so it
was no longer needed, and in 9 cases it was doing slight harm. We have not looked at which
edges took over, so that part is inferred from the losses, not observed.

**Concluded.** Card E-002 closes on its claim branch: the reversals are mostly the search
deleting edges the evolved circuit had stopped needing but the starting circuit relied on (31 of
36). In plain terms, an edge worth 0.05 of loss at the start can be worth nothing, or slightly
less than nothing, 100 swaps later, once the circuit around it has changed. The test covers only
the 36 reversed swaps. Whether the search's gains in general come from deletions is a separate
question (T-008). *(16:08: answered in E-003, below.)*

### E-003: removal versus addition across all accepted swaps (15:39–16:08)

Card E-003, from thread T-008; Test 8 in `EXPECTATIONS.md` was written first.
`src/split_all_swaps.py` → `results/split_all_swaps_seed0.json` and its log. For each of the 233
accepted swaps, the circuit where it was kept was rebuilt by replaying the run and scored with
only the removal and with only the addition (432 scorings, 25.6 minutes). A part that changes no
active edge after pruning was counted as zero without scoring: 40 removals took out only
dangling edges; every addition changed the active edges.

**Observed.**

- Checks: the rebuilt circuits match the run's logged losses exactly at every 25th swap (gap
  0.0), and on E-002's 36 swaps the removal and addition effects agree with E-002's to within
  3e-7.
- Of the total gain of 1.698, removals carry 1.372 (81%), additions 0.284 (17%), and the
  interaction between them 0.042 (2.5%).
- The gain is concentrated early, and so is the deletion:

  | swaps | share of total gain | from removals | from additions |
  |---|---|---|---|
  | 1–10 | 71.3% | +1.194 | −0.015 |
  | 11–25 | 8.6% | +0.137 | +0.008 |
  | 26–50 | 5.7% | +0.045 | +0.052 |
  | 51–100 | 4.4% | +0.004 | +0.073 |
  | 101–150 | 4.6% | +0.001 | +0.072 |
  | 151–233 | 5.4% | −0.008 | +0.094 |

- The 7th swap alone is 0.555 of the 1.698, and it is a pure deletion. The ten largest gains are
  all among the first 14 swaps and hold 72% of the total.
- Counting only the 118 swaps that gained at least 0.001: 69 are addition-driven and 47
  deletion-driven. Before swap 26, 22 of 25 are deletion-driven; from swap 51 on, 56 of 74 are
  addition-driven.

**Interpreted.** The search has two phases. In its first 25 or so swaps it removes edges from
EAP-IG's starting circuit that were making it less faithful, and that is where 80% of the
improvement comes from. The remaining 183 swaps add 14% between them, and that part comes from
what it adds, which fits the attribution-guided additions and the rise in active edges (146 to 159).
Why EAP-IG's top-162 contains edges whose removal helps this much is not known from this run.
One candidate is that MIB selects edges by absolute attribution score, which keeps edges with
large negative scores. That has not been checked (T-009). *(16:17: checked in E-004, below; in between by the card's rule.)*

**Concluded.** Card E-003 lands on its deletion branch by its own measure: removals carry 81%
of the gain. The card's claim sentence also said the additions are "mostly placeholders". That
is true of the first 25 swaps and false after: from swap 51 on, the additions carry all of the
gain. The summed share tested only the first half of the claim, and the claim is narrowed to
what was measured. The search gets most of its improvement by deleting edges early, and its
later, smaller improvements by adding them.

### E-004: the sign of the early-deleted edges' scores (16:15–16:17)

Card E-004, from thread T-009; Test 9 in `EXPECTATIONS.md` was written before any signs were
looked at. `src/deleted_edge_signs.py` → `results/deleted_edge_signs_seed0.json`. Stored EAP-IG
scores only.

**Observed.**

- The early-deleted edges are those removed by the 22 deletion-driven swaps among the first 25
  that gained at least 0.001: 30 edges, all from the starting circuit.
- 17 of the 30 (57%) have negative scores, against 63 of the 162 starting edges (39%).
- Their ranks by absolute score in the starting circuit run from 2 to 162. They are spread over
  the whole circuit, not concentrated among its smallest edges.
- Seen after the result, by size of effect:
  - All 8 edges removed in swaps 1–6 are negative. They run from heads 9.6, 9.9, 10.1 and 10.10
    into the queries of heads in layers 10 and 11, plus one edge from 5.5 into MLP 6.
  - Swap 7 (gain 0.555, a third of the search's total) removed the edge from head 10.7 to the
    logits. Its score is −0.170, the second largest in size of all 162, and it was never added
    back. The same swap also removed a small positive edge (8.10 into the query of 10.6).
  - Among the 14 single-edge deletions, 73% of the removal gain comes from negative-score edges.

**Interpreted.** By count, the sign explains the early deletions only partly. By size, the
deletions that matter are almost all negative. Head 10.7 is, as we recall it, one of the two
negative name-mover heads in Wang et al. (2022): heads that write *against* the correct name.
That is to be checked against the paper before the writeup. (Checked 16:23: Wang et al. 2022,
Section 3.1, names 10.7 and 11.10 as Negative Name Movers; see `results/events.jsonl`.) If so, the search's single largest
improvement is removing a negative name mover's direct line to the output. EAP-IG ranks that
line second because its effect is large, whatever its direction. The by-size reading was chosen
after seeing the data, so it is a hypothesis here, not a result. Seeds 1 and 2 test it (Test
11).

**Concluded.** Card E-004 closes in between: 57% against 39% is not the twice the card asked for.
The sign of an edge's score does not by itself pick out the edges the search deletes.

### Seeds 1 and 2 (from 16:17)

Card E-005, from thread T-007. Tests 10 and 11 were written first (`EXPECTATIONS.md` saved at
16:17:29; the chain started at 16:17:30). `src/run_seeds.sh` runs seed 1 and then seed 2, each
through the search, replay and held-out test, followed by E-001's wiring split and the E-002,
E-003 and E-004 analyses. The seeds run one at a time because swap was at 12.2 of 13.3 GB and
each run holds about 4 GB. Expected done around 02:30.

#### Seed 1 (16:17:30–21:48:30)

Seed 1 took 5 h 31 min against the 5 hours planned: the search alone took 16,309 s (4 h 32 min)
for 3,997 scorings, and the four analyses took 38 minutes. Seed 2 started at 21:48:36, so the
chain now ends around 03:20 instead of 02:30.

**Observed.** Files `results/*_seed1.json` and their logs. Seed 0's number follows in brackets.

- Search: loss 2.750 → 1.074 (1.052), 194 accepted swaps (233). Start and final circuit share
  edges at Jaccard 0.486 (0.373).
- Held out: faithfulness 0.525 → 0.929 (0.911); active edges 146 → 159.
- Replay (E-001's test): 54 of 194 accepted swaps are replayable on the start, and they account
  for 84% of the loss reduction (86%). 23 of the 54 reverse beyond 2 SE: **42.6%** (47.4%). The
  paper's gate is passed: verdict "holds".
- Consecutive pairs: rank correlation 0.83, 95% CI 0.74–0.91 (0.80, 0.71–0.89); 21 of 185 pairs
  reverse sign (22 of 228).
- Wiring split: 14 of the 54 replayable swaps reverse with the start's wiring unchanged, 26% (13
  of 76, 17%). The other 9 reversals involve changed wiring.
- E-002's split of the 23 reversals: 16 removal-driven, 7 addition-driven, none both (31, 5, 0
  of 36). All 16 removals are nearly free where kept (31 of 31). The script's branch is
  "neither", because the claim branch asks for at least 24 removal-driven reversals as a count,
  and seed 1 has only 23 reversals in all. That threshold was sized to seed 0's 36. The branch is
  recorded as the rule gives it; as a share, 16 of 23 is 70% (86%).
- E-003's split of all 194 swaps: removals carry 1.365 of the 1.676 gain, 81% (81%). First 50
  swaps: removal share 92% (95%); after swap 50: 1% (−1%). Branch: deletion.
- E-004's sign check on the first 25 swaps: 18 edges deleted in deletion-driven swaps, 16 of them
  in the start circuit; 56% have negative scores, against 39% of the start's edges (57%).
  Single-edge deletions: negative edges carry 96% of their removal gain (73%). Branch: neither.
- Head 10.7 → logits: removed at swap 3 (generation 3), alone (with one addition), gain 1.093.
  In seed 0 it went at swap 7 together with a8.h10 → a10.h6 query, gain 0.555. Not in either
  final circuit.

**Test 11's predictions on seed 1** (computed as written, from the two files above):

1. 10.7 → logits deleted within the first 25 swaps and absent at the end: yes (swap 3).
2. Deletion-driven swaps among the first 25 with gain ≥ 0.001: 14, summed removal effect 1.305.
   Swaps whose removed edges are all negative carry 91% of it: yes. But swap 3 alone is 1.093 of
   the 1.305. Without it, the all-negative share is 45%.
3. Removals carry 1.321 of the first 25 swaps' 1.394 gain, 95%: yes (98% in seed 0).

**Interpreted.** Seed 1 repeats seed 0's picture at about the same size: a large share of strict
reversals, gained mostly by early deletions, with 10.7 → logits the single largest. Prediction 2
holds mostly because of that one edge. Found while checking: prediction 2 as worded would have
failed on seed 0 itself (42%), because seed 0's swap 7 also removed a small positive-score edge
(score +0.006), so the swap does not count as all-negative. The prediction was meant to restate
what seed 0 showed, and I did not compute it on seed 0 before writing it. Reading prediction 2
on its own is therefore weak evidence for the by-size reading; prediction 1 is the strong one.

**Concluded so far.** Seed 1 passes the gate at 42.6%, inside Test 10's guess of 25–55%. All three
Test 11 predictions hold for seed 1. E-005 waits for seed 2.

#### Seed 2 (from 21:48:36), interim at 22:19

**Observed** (`results/run_seed2.partial.json`, generation 75). Loss 1.215 after 47 accepted
swaps, ahead of seeds 0 and 1 at the same generation (1.288 and 1.286). The largest swaps so far:
swap 6, gain 0.382, removed a9.h9 → a10.h7 query; swap 1, 0.218, removed a9.h9 → a11.h2 query;
swap 5, 0.175; swap 2, 0.173, removed a9.h9 → a10.h2 query. 10.7 → logits has not been removed.

**Interpreted.** Test 11's prediction 1 already fails for seed 2: the edge was not deleted within
the first 25 swaps. Seed 2 cut name mover 9.9's line into 10.7's query instead. In seed 0 (E-006)
these two cuts did the same job, and whichever came first took most of the gain. If that holds
here, 10.7 → logits is now cheap to keep, and the search has little reason to remove it. That is
a hypothesis, not tested (thread T-013).

#### Seed 2 (21:48:36–02:24:58)

The search took 13,499 s (3 h 45 min) for 3,996 scorings, and the four analyses 32 minutes.

**Observed.** Files `results/*_seed2.json` and their logs. Seeds 0 and 1 follow in brackets.

- Search: loss 2.750 → 1.009 (1.052, 1.074), 206 accepted swaps (233, 194). Jaccard between
  start and final circuit 0.434 (0.373, 0.486).
- Held out: faithfulness 0.525 → 0.925 (0.911, 0.929); active edges 146 → 160.
- Replay: 67 of 206 accepted swaps are replayable, 90% of the loss reduction. 22 of the 67
  reverse beyond 2 SE: **32.8%** (47.4%, 42.6%). Verdict "holds".
- Consecutive pairs: rank correlation 0.78, 95% CI 0.67–0.87 (0.80, 0.83); 30 of 203 pairs
  reverse sign.
- Wiring split: 12 of the 67 reverse with the start's wiring unchanged, 18% (17%, 26%).
- E-002's split: 15 removal-driven, 7 addition-driven, none both. All 15 removals nearly free
  where kept. Branch "neither", for the same reason as seed 1 (the count threshold of 24); as a
  share, 15 of 22 is 68% (86%, 70%).
- E-003's split: removals carry 1.315 of the 1.741 gain, 76% (81%, 81%). First 50 swaps 87%
  (95%, 92%); after swap 50, −14% (−1%, 1%). Branch: deletion.
- E-004's sign check: 22 edges deleted in deletion-driven swaps among the first 25, 21 of them in
  the start; 50% negative against 39% of the start (57%, 56%). Single-edge deletions: negative
  edges carry 95% of their removal gain (73%, 96%). Branch: neither.
- 10.7 → logits was never removed and is in the final circuit. The first six swaps (gains 0.218,
  0.173, 0.168, 0.139, 0.175, 0.382) include four cuts of a name mover's line into a query:
  9.9 → 11.2 (swap 1), 9.9 → 10.2 (swap 2), 9.6 → 10.7 (swap 3, with a5.h5 → a7.h3 value) and
  9.9 → 10.7 (swap 6).

**Test 11's predictions on seed 2:** 1 fails on both halves (never removed; in the final
circuit), which is what we said would surprise us. 2 holds: 17 deletion-driven swaps in the
first 25 with gain ≥ 0.001, summed removal effect 1.290, 81% from all-negative swaps. 3 holds:
removals carry 1.286 of the first 25 swaps' 1.448 gain, 89%.

**Interpreted.** Seed 2 reaches the same faithfulness by a different early route: it cuts the
name movers' lines into several heads' queries, head 10.7's among them, instead of cutting 10.7's
output. E-008 below measures what that did to the output edge's value.

**Concluded.** E-005 closes on its claim: every seed above 10% and the pooled share 81 of 197,
41.1%, above 30%. The share varies by seed (33% to 47%), and seed 0, the one the draft was
written from, is the highest. Test 11's prediction 1 failed in one seed of two, so "the search
always deletes 10.7 → logits early" is not a result; predictions 2 and 3 held in both.

### E-006: near-start agreement on either side of swap 7 (16:29–16:30)

Card E-006, from thread T-011; Test 12 was written first. `src/near_start_split.py` →
`results/near_start_split_seed0.json`. Stored replay rows only.

**Observed.**

- Swaps 1–7 (loss moved 0 to 0.52 from the start): rank correlation 0.96, n = 7.
- Swaps 8–15 (loss moved 1.07 to 1.27): −0.04, n = 7.
- Two rows explain most of it:
  - Swap 7 (cut head 10.7's edge to the output) gains 0.555 where it was made, and would gain
    1.219 on the starting circuit.
  - Swap 9 removed name-mover head 9.9's edge into head 10.7's query (score −0.053). It would
    gain 0.998 on the starting circuit, but made two swaps after swap 7 it gained 0.029.

**Interpreted.** Swaps 7 and 9 each cut head 10.7 off from part of the circuit, one at its
output and one at its input. Whichever comes first takes most of the gain. This is the paper's
epistasis between two specific swaps that do the same job, and it is the large early change
that breaks the near-start agreement.

**Concluded.** Card E-006 closes on its claim. Before swap 7 a swap's effect at the start
predicts its effect where kept (0.96, as in the paper's Qwen); after it, it does not. Counted
in swaps, the "near start" bin mixed the two. With 7 swaps a side this is a large difference on
few points. It gets repeated over the three seeds when they land, though each seed's large
change may come at a different swap.

### E-007: when each reversed deletion switched off (02:25–03:14)

Card E-007, from thread T-012; Test 13 was written first. `src/switch_off.py` →
`results/switch_off_seed0.json`. 868 scorings, 2,773 s. The cost at the start and where kept
were each rebuilt and match E-002's to within 4e-7.

**Observed.**

- 30 of the 31 removal-driven reversals of seed 0 are sharp, and all 30 have their largest step
  between S_6 and S_7. The 31st (swap 21, cost 0.029 at the start) drops most at the same step
  but carries on falling after it, so its largest step is under half its fall.
- Swap 19 (10.1 → logits): cost 0.373 at the start, 0.384 at S_6, −0.122 at S_7, −0.006 where
  kept.
- At S_7, 29 of the 31 costs are negative: right after swap 7, removing any of those edges would
  have improved the circuit. Summed over the 31: 3.04 at the start, 3.07 at S_6, −0.94 at S_7.
- No cost rose more than 0.052 above its starting value before swap 7. After swap 7 several rose
  from below zero back towards zero before they were kept.
- The 31 swaps removed 37 edges, in layers 0 to 10. In S_6, 24 have a path into head 10.7 and 13
  do not. Head 10.7 still had three other outgoing edges then (into 11.6's and 11.10's queries
  and MLP 10).

**Interpreted.** "Took over" was wrong as a description. Nothing upstream took over anything:
one swap, the cut of head 10.7's edge to the output, flipped the value of 30 deletions at once,
most of them from "needed" to "worth removing". Swap 7 changes only what reaches the output
directly, so for the 13 edges with no path into 10.7 it cannot change what removing them does
to the circuit's logit difference, apart from the final layer norm. What it can change is where
the circuit's logit difference sits relative to the full model's, and the loss is the absolute
gap between the two. That is a hypothesis; card E-009 tests it.

**Concluded.** E-007 closes on its claim, and the header can name the swap: swap 19's edge
stopped mattering at swap 7. Whether "stopped mattering" means the edge stopped doing anything,
or the loss stopped penalising what it did, is E-009's question.

### E-008: head 10.7's other line after the first cut (03:14–03:31)

Card E-008, from thread T-013; Test 14 was written first. `src/edge_along_path.py` →
`results/edge_along_path.json`. 290 scorings, 900 s; every rebuilt loss matches the run's log.

**Observed.** The gain is what removing the edge would improve the loss on S_j; positive means
the edge is worth removing.

- Seed 1, 9.9 → 10.7 query: 0.949 at the start, 0.905 at S_2, −0.059 at S_3 (swap 3 cut 10.7's
  output). That step is 98% of the fall. It stays below zero to the end (−0.01 to −0.12) and is in
  seed 1's final circuit.
- Seed 2, 10.7 → logits: 1.229, 1.019, 0.811, 0.678, 0.542, 0.322 over S_0 to S_5, then −0.025 at
  S_6 (swap 6 cut 9.9's line into 10.7's query). The largest step is swap 6 (0.347), 25% of the
  fall. From S_6 to about S_140 the gain stays within ±0.03; from about S_145 it is −0.12 to
  −0.20, so the edge then does work in seed 2's circuit. It is in seed 2's final circuit.
- Before their cuts: in seed 0, 10.7 → logits was worth 0.527 at S_6 (it gained 0.555 at swap 7,
  with a second edge), and 9.9 → 10.7 query fell from 0.612 at S_6 to 0.078 at S_7 and 0.003 at
  S_8 (the largest step, swap 7, is 57% of its fall). In seed 1, 10.7 → logits was worth 1.093 at
  S_2; in seed 2, 9.9 → 10.7 query 0.382 at S_5. Each matches the gain its seed took.

**Interpreted.** Two seeds cut head 10.7 out at one end and the other end then had nothing left
to give: in seed 0 output first then input, in seed 1 output only. Seed 2 wore the output edge's
value down over six swaps, four of which cut name movers' lines into queries, and it was worth
nothing by swap 6. So no seed left a large gain untaken. The six-step fall in seed 2 is not what
the claim branch described.

**Concluded.** E-008 closes on "neither" by its rule. Finding 6 is worded on the series: removing
10.7 → logits was worth 1.23 at the start of every seed. Seeds 0 and 1 took what was left of that
gain at swaps 7 and 3 (0.555 and 1.093 by then); in seed 2 six earlier swaps each took part of it,
and it was worth nothing from swap 6.

### E-009: is each reversal in the swap or in the loss? (03:40–03:56, 30 December)

Card E-009, from thread T-014, raised by E-007. Test 15 was written first (03:40). Started
without asking, since the user was asleep: it checks a mechanism the page was about to state
in public. `src/loss_or_model.py` → `results/loss_or_model.json`. 241 scorings, 718 s; the start
effects and kept gains it rebuilds match the run's to within 5e-7.

**Why the question.** The paper's loss is the mean over prompts of |circuit's logit difference −
full model's|. A change that lowers the logit difference by the same amount in two places hurts
a circuit that is below the full model's value and helps one that is above it. Geneticists call
the general case global epistasis: changes add up on a hidden trait, and a nonlinear map turns
the trait into fitness (Otwinowski, McCandlish and Plotkin, PNAS 2018). Here the trait would be
each prompt's logit difference and the map the absolute gap to the full model.

**Observed.**

- Where the circuits sit. The start is below the full model's logit difference on 91% of the
  training prompts, by 2.38 on average. One early swap in each seed lifts it to about the full
  model's level: seed 0 from 15% of prompts above at S_6 to 56% at S_7 (swap 7, the cut of 10.7 →
  logits), seed 1 from 11% at S_2 to 46% at S_3 (swap 3, the same cut), seed 2 from 19% at S_5
  to 50% at S_6 (swap 6, the cut of 9.9 → 10.7 query). Every circuit a reversal was kept on has
  41% to 56% of prompts above the full model (mean gap −0.36 to +0.35); the final circuits 48–49%.
- What the swaps do. All 81 strict reversals lower the logit difference on the start. Where
  kept, 56 still lower it; of the other 25, 10 change it by less than a fifth of their starting
  change and 15 raise it. (Corrected at 04:02; first written as "most of the other 25 have an
  effect of about zero there", from a glance at the log.)
- The start's own change, moved to the circuit where each swap was kept, would help for 41 of the
  81 and cost under a tenth of the starting cost for 21 more. Across
  prompts, the median correlation between a swap's effect at the start and where kept is 0.71.
- The split. Moving each swap's start effect to the circuit where it was kept reproduces 90% of
  the summed swing (seeds 0, 1, 2: 86%, 90%, 99%). Measured the other way round, moving the kept
  effect to the start, the loss part is 61% (58%, 44%, 83%); the average of the two orders is
  76%. Per reversal, the median is 95%, and 72 of 81 are at two thirds or more.
- Removal-driven reversals (62, 93% of the swing): 91% one way, 66% the other. Addition-driven
  (19, 7%): 87% and −2%.
- Swap 19 of seed 0 (10.1 → logits): it lowers the logit difference by 0.40 at the start and by
  0.28 where kept. At the start that costs 0.373; on S_18 (52% of prompts above the full model)
  it gains 0.007. The start's own effect moved to S_18 would cost 0.003.
- For 43 of the 81, the kept effect moved to the start would still cost more than half of what
  the start effect did. For 14, either move alone makes the swap nearly free (both
  explanations would do it).

**Interpreted.** Most of the reversal the paper's test counts in GPT-2 is the circuit crossing
the full model's logit difference. The starting circuit gives too little logit difference on
almost every prompt, so anything that lowers it hurts. Once an early swap brings it up to the
full model's level, a change that lowers the logit difference helps on about as many prompts as
it hurts, and the deletions the start relied on become free. The header's example, 10.1 →
output, still does work where it was removed (0.28 of logit difference); it stopped mattering
to the loss, not to the output. The order of the split matters because the loss is linear at
the start (nearly every prompt below) and kinked near the full model's value, so the lower
number, 61%, is the safer one to lead with.

**Concluded.** E-009 closes on the loss branch. By the rule written first, most of the paper's
epistasis in GPT-2 at 0.5% comes from where the circuit sits relative to the full model's logit
difference, not from a change in what the swap does. That is a different reading of the
paper's "edges do not have context-free values": true of the loss, but for most of these
reversals the swap's effect on the model's output barely changed. Not tested: whether the same
holds in the paper's Qwen setting (T-016), and whether a ranking on the signed logit
difference would hold up (T-015).

### E-010: does a ranking made once at the start hold up, on the signed effect? (21:30–21:59, 31 December)

Card E-010, from thread T-015, time-boxed to one run. Test 16 was written first (21:30; its
hash is in `results/events.jsonl`). `src/signed_ranking.py` → `results/signed_ranking.json`.
484 scorings, 1,709 s; the start effects and kept gains it rebuilds match the run's to within
5e-7.

**Why the question.** E-009 measured the 81 reversals' summed swing. The paper's conclusion is
about ranking: an edge has no context-free value, so a ranking made once can't be trusted. If
the swaps' effects on each prompt's logit difference stayed put, a ranking made once on that
signed effect, with the loss applied at the circuit's current position, would hold up where the
paper's statistic does not.

**Observed.** Spearman correlations across the 197 replayable swaps of the three seeds, with
bootstrap 95% intervals (A: gain at the start against gain where kept, the paper's statistic;
B: mean change in logit difference at the start against where kept; C: the start's per-prompt
effect scored on the circuit where the swap was kept, against the gain there):

- Swaps 60 or more in (80): A 0.04 [−0.20, 0.28], B 0.59 [0.37, 0.74], C 0.26 [0.00, 0.48].
  By seed, C is 0.49, −0.21 and 0.30 (34, 19 and 27 swaps).
- Swaps before 60 (117): A 0.32 [0.13, 0.48], B 0.71 [0.56, 0.85], C 0.65 [0.50, 0.77].
- All 197: A 0.20, B 0.67, C 0.55.
- Across prompts, the median correlation between a swap's effect at the start and where kept
  is 0.78 for the early swaps and 0.52 for the late ones (swaps that change nothing at the
  start left out).
- Seen after the result: 7 of the 80 late swaps change nothing at the start (every one adds an
  edge) and carry 2% of the late swaps' summed gain. Without them C is 0.31.

**Interpreted.** Scoring the start's effect at the circuit's current position does better than
the paper's statistic everywhere (0.65 against 0.32 early, 0.26 against 0.04 late), so part of
what the paper's statistic loses is the loss. But late in the search the per-prompt effects
themselves change: the order of the mean effects survives moderately (B 0.59), while the
pattern across prompts, which decides the gain near the full model's value, does not. The
missing-path explanation written in Test 16 accounts for little of it (7 swaps, 2% of the gain).

**Concluded.** E-010 closes on the "fails" branch: C on the swaps 60 or more in is 0.26, below
the 0.4 written first, though its interval reaches 0.48. A ranking made once at the start, even
on the signed effect and scored at the current circuit, does not predict the late swaps' gains.
For those swaps the paper's conclusion about ranking holds on GPT-2 beyond the loss. For the
first 60 swaps it holds up fairly well (0.65). E-009's reading stands for the reversals'
summed swing; it does not extend to ranking every swap.

### Deviations from the paper

- Our scorer instead of MIB's `evaluate_graph`; checked equal to within 3e-5.
- CPU, float32, instead of a GPU.
- Three seeds, as the paper, but one budget; the paper's epistasis analysis is on
  Qwen-2.5-0.5B at 0.1%, not GPT-2 at 0.5%.
- TransformerLens 3.9.0 and the `cuda` patch, both forced by the code as published.

### Side questions raised in conversation (threads)

- T-004: do two knowledge edits' effects on a two-hop answer add? (the same replay test,
  applied to edit-reach)
- T-005: does what an edit writes predict success better than where it writes? Hase et al.
  (2023, arXiv 2301.04213, abstract checked) found per-fact causal tracing does not predict
  the best layer to edit, while the layer itself does; they did not test the written vector.
- T-006: do the reversals come from the removed edge rather than the added one? (from the
  results above)
- T-007: is the 47% stable across seeds? (the paper pools three)
- T-008: across all 233 accepted swaps, how much of the search's gain comes from the removal
  and how much from the addition? (from E-002)
- T-009: are the early deletions the starting circuit's negative-score edges, which MIB's
  selection by absolute attribution score keeps? (from E-003)
- T-010: in seeds 1 and 2, do the large early deletions again come from negative-score edges,
  and is 10.7 → logits deleted early? (predictions written before the seeds ran: Test 11)
- T-011 answered by E-006; T-012 by E-007; T-013 by E-008.
- T-014: are the reversals in what a swap does to the logit difference, or in the loss's
  absolute value? (from E-007; answered by E-009: mostly the loss)
- T-015: is the circuit additive on the signed logit difference? T-016: does E-009 hold in
  Qwen at 0.1%? (both from E-009, open)
