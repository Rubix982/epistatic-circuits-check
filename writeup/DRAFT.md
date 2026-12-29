# Writeup draft: checking "Evolutionary Search for Epistatic Circuits" on GPT-2

*Draft 1, 2026-12-29, from seed 0 only. Seeds 1 and 2 are running (card E-005, done around
02:30 on 30 December). Every number here is copied from `results/`. The page itself will compute
its numbers from those files, so this draft is the story and the plan, not the page.*

---

## The plain sentence

A new paper says that when you search for a small circuit inside a language model, a part's
value depends on which other parts are present. In GPT-2 we found the same, more strongly:
of the swaps the search kept that can also be tried on the circuit it started from, 47% make
that starting circuit worse. Most of these swaps are deletions. The search removes edges the
starting circuit relied on, after the rest of the circuit has stopped needing them.

## Header (first screen)

What it says, then why, drawn.

- **Title:** An edge GPT-2's circuit needs at the start can be useless 18 swaps later
  *(swap 19: removing head 10.1's edge to the output costs the starting circuit 0.373 and gains
  0.0065 where the search made the swap.)*
- **Standfirst:** We ran the paper's search on GPT-2 small and replayed every swap it kept on
  the circuit it started from. 36 of the 76 that could be replayed made it worse by more than
  two standard errors. In the paper's own model the share was 14%.
- **The why, drawn:** a before-and-after pair of circuit maps of GPT-2's 144 heads.
  - Left: the starting circuit (EAP-IG's top 162 edges). The edge from head 10.7 to the output
    is drawn thick and red.
  - Right: the same circuit after swap 7, with that edge gone. A loss counter drops from 2.23 to
    1.68.
  - Then a third state, swap 19: by now deleting the edge from head 10.1 to the output gains
    0.0065, so the search makes the deletion. Replayed on the starting circuit, the same deletion
    costs 0.373.
  - The caption carries the mechanism: *the starting circuit needed that edge; by the end,
    the rest of the circuit had taken over its job.*

## The claims, as the paper makes them

Paper: Chawla, Boccarella and Lovato, "Evolutionary Search for Epistatic Circuits in LLMs",
arXiv 2612.35760, 21 December 2026. Quotes are copied from `paper/2612.35760.txt`, to be checked
by script before publishing.

Shown as a claims board, each quote with a verdict chip:

| # | The paper says | What we found in GPT-2 | Chip |
|---|---|---|---|
| 1 | GPT-2 IOI at 0.5%: held-out faithfulness rises from 0.53 with EAP-IG (Table 6) to "0.92 [0.90, 0.94]" over three runs (Table 5) | 0.525 → 0.911, one run | reproduced |
| 2 | "about a quarter of beneficial mutations are harmful if we apply them to the warm start circuit" (Qwen-2.5 IOI, 0.1%) | half (38 of 76), and 36 of 76 beyond two standard errors (paper: 24 of 167) | holds, larger |
| 3 | "Epistasis also grows systematically with mutational distance d" … "starts at 0.95 within the first 15 accepted mutations, then drops steeply … (γ = 0.28 for d > 60)" | 0.96 for the first 7 swaps, then about 0 once swap 7 has changed the circuit; 0.10 beyond 60 | holds, sooner |
| 4 | "Consecutive mutations are nearly additive" … "(Spearman ρ = 0.92 …)", with sign reversals in "50 pairs (11%)" | 0.80 (0.71–0.89); 22 of 228 pairs (9.6%) | weaker |
| 5 | "Edges therefore do not have context-free values." | holds; mostly through deletions of edges the start relied on | holds, with a mechanism |

The paper measured claims 2–5 in Qwen only. That is why GPT-2 was the test.

## Findings, one per line

1. The paper's search reproduces on GPT-2: held-out faithfulness 0.525 → 0.911 (paper 0.53 →
   0.92).
2. The paper's epistasis holds in GPT-2, and more strongly: 47% of replayable swaps reverse
   (paper, Qwen: 14%).
3. It is not only wiring: 13 of the 76 reverse even when the swap changes exactly the same edges
   in both circuits.
4. The reversals are deletions: in 31 of 36, removing the edge alone does the damage at the start,
   and where kept, that removal was free or helped.
5. Most of the search's gain comes from early deletions: 71% of all of it in the first 10 swaps,
   and from swap 51 on, the gains come from additions.
6. The biggest single gain deletes the edge from head 10.7, a "negative name mover", to the
   output. It is a third of all gain. (Seen after the fact; seeds 1 and 2 test it.)
7. Agreement with the start falls as the paper says, but at once: 0.96 for the first 7 swaps,
   about 0 after swap 7. Swaps 7 and 9 both cut head 10.7 off, and whichever comes second is
   worth little.

## One section per finding

Each: a heading, one interactive on the real data, one or two sentences of caption, and the
file it reads.

### 1 · The search reproduces

- **Figure:** the training loss over 800 generations, one tick per kept swap (233), with
  held-out faithfulness at both ends (0.525, 0.911) and the paper's range (0.90–0.94) as a band.
- **Interaction:** hover a tick to see that swap's generation, gain, and the edges it removed
  and added, by name (for example `a9.h6 → a10.h2 (query)`).
- **Caption:** 233 swaps kept out of 4,000 tried; the loss fell from 2.75 to 1.05.
- **Data:** `run_seed0.json` (`accepted`, `losses`, `held_out`).

### 2 · Swaps that helped late, replayed at the start

- **Figure:** the replay scatter. Each of the 76 replayable swaps is a point. x is its effect
  where the search kept it, y its effect on the starting circuit, on symmetric-log axes with the
  y = x line. Colours match the paper's three kinds: within a factor of two, changed by more,
  sign reversed.
- **Interactions:**
  - click a point for its swap card: edges by name, both effects with error bars, and (for the
    36 reversals) the removal-only and addition-only split;
  - a toggle for "only swaps that change the same edges in both circuits" (30 of 76).
- **Caption:** points below zero helped where they were kept and hurt at the start: 38 of the
  76, and 36 by more than two standard errors.
- **Data:** `run_seed0.json` (`replay.rows`), `reversal_wiring_seed0.json`,
  `split_reversals_seed0.json`.

### 3 · Not only wiring

- **Figure:** two small panels with the same scatter: different wiring (46) and same wiring (30).
- **Caption:** pruning drops edges with no path from input to output, so a swap can change
  different edges in different circuits. Setting all of those aside, 13 of 76 (17%) still
  reverse, above the 10% line we set before the run.
- **Data:** `reversal_wiring_seed0.json`.

### 4 · The reversals are deletions

- **Figure:** a stepper over the 36 reversals. Each step shows the swap as two bars at the start
  (removal, addition) and two where kept, so the reader sees the removal bar flip from a large
  cost to about zero.
- **Example step:** swap 19 removes the edge from head 10.1 to the output. At the start that
  removal costs 0.373; where it was kept, 18 swaps in, it gains 0.0065.
- **Caption:** in 31 of 36, the removal alone carries the cost at the start. Where kept, 21 of
  those removals were free and 9 improved the circuit.
- **Data:** `split_reversals_seed0.json`.

### 5 · Most of the gain is early deletion

- **Figure:** cumulative gain against swap number, split into removal and addition, with a
  brush to select any range of swaps and read the two shares live.
- **Default view:**
  - swaps 1–10: 71% of all gain, 99% of it from removals;
  - swaps 51–233: 14% of all gain, all of it from additions.
- **Caption:** the first ten swaps were the first ten generations, about three minutes of
  computing (the first 25 generations took 444 s); the loss fell from 2.75 to 1.54.
- **Data:** `split_all_swaps_seed0.json`.

### 6 · The biggest deletion is a negative name mover

- **Figure:** the circuit map again, edges coloured by the sign of their EAP-IG score (the
  ranking that built the starting circuit). The 30 early-deleted edges are marked.
- **Interaction:** click an edge for its score, its rank by size among the 162, and when the
  search removed it.
- **Caption:**
  - Head 10.7 → output has the second-largest score in size, and it is negative. Wang et al.
    (2022) identify 10.7 as one of two heads that "contribute negatively to the logit
    difference" (their Section 3.1).
  - MIB builds the starting circuit from the largest scores in size, whatever their sign, so the
    edge gets in. Removing it was the largest single improvement.
  - By count, though, the sign explains only part of the early deletions: 57% are negative,
    against 39% of the whole circuit.
  - This reading came after seeing the data. Seeds 1 and 2 test it as written predictions.
- **Data:** `deleted_edge_signs_seed0.json`, `eap_ig_inputs_gpt2_ioi.json` (scores), graph node
  names.

### 7 · Agreement falls at once, not gradually

- **Figure:** the replayed effects at the start against where kept, for swaps 1–15, with swap 7
  marked as a line. Points before it lie on y = x, and points after it scatter.
- **Interaction:** a pair view of swaps 7 and 9. Each is drawn as a cut on head 10.7 (output
  line, query line), with its gain when it comes first (1.22 and 1.00 at the start) and when it
  comes second (swap 9: 0.03).
- **Also:** the distance chart with a bin slider, and the consecutive-pairs scatter (0.80, the
  paper's 0.92), kept as a smaller panel.
- **Caption:** swaps 1–7 agree at 0.96, the paper's 0.95; swaps 8–15 at −0.04. Counting distance
  in swaps hid a circuit that had already changed most of the way. Seven points a side; the
  seeds will repeat it.
- **Data:** `near_start_split_seed0.json`, `run_seed0.json` (`replay.rows`, `replay.pairs`).

## What we expected, written before each result

A board of the 13 tests in `EXPECTATIONS.md`. Each row shows the expected range as a bar, the
outcome as a marker, and a chip: met, partly, or surprised us. The file's SHA-256 at first
writing is in `results/events.jsonl`, so a reader can see the expectations came first.

The rows that matter:
- Test 4: we expected 5–20% and got 47%.
- Test 8: we expected removals to carry 35–60% of the gain and got 81%.
- Test 9: we expected the claim and got "in between".

Tests 10, 11 (seeds) and 13 (E-007) are pending; Test 12 came out on the claim we gave 30%.

## One real example from the data

Swap 7, as the run recorded it (a "route" swap: two edges out, two in):

- generation 7;
- removed `a10.h7 → logits` (EAP-IG score −0.1703) and `a8.h10 → a10.h6 (query)` (+0.0061);
- added `a0.h4 → a1.h9 (key)` and `a1.h9 → a5.h9 (query)`, both scored about 0;
- loss 2.2342 → 1.6794 on the 1,000 training prompts.

E-003 shows the gain is the removal's: removing the two edges alone gains 0.555, and adding the
two edges alone changes nothing.

## How the test changed as it ran

1. MIB's own scorer took 45 s per circuit on this Mac. The search needs 4,000 of them, so we
   wrote a scorer that computes only the circuit's own parts. It matched MIB's prompt by prompt
   to within 3e-5.
2. The first check of that scorer used random circuits. They pruned to nothing, so the check
   tested nothing. We redid it with real EAP-IG circuits and swaps.
3. We expected 5–20% reversals and got 47%. Before believing it, we split out reversals that
   wiring alone could explain. 17% remained.
4. We guessed the reversals were deletions, wrote that down as a test, and it held (31 of 36).
5. We asked whether the whole search works by deletion. By the measure we wrote down, yes (81%).
   But we had also claimed the additions were "mostly placeholders", and that was false after
   swap 50. We narrowed the claim. Lesson: a claim about each swap needs a count over swaps, not
   a total.
6. We guessed the early deletions were negative-score edges. By the measure we wrote down, the
   answer was in between (57% against 39%). The largest deletions were negative, but we saw that
   after the fact, so we turned it into predictions for two more seeds.

## Limits

- One seed. The paper pools three. Seeds 1 and 2 are running, and the page should say so until
  they land.
- One model, one task, one budget (GPT-2 small, IOI, 0.5%). The paper's epistasis numbers are
  from Qwen-2.5 at 0.1%, so the comparison is across both model and budget.
- Our own scorer, not MIB's. It was checked equal to within 3e-5, on CPU in float32.
- The replays use the 1,000 training prompts, as the paper's do. The held-out prompts were used
  only for faithfulness.
- The wiring split and cards E-002 to E-004 were designed after E-001's result. Each wrote its
  own branches before it ran, but the questions themselves came from the result.
- Finding 6's reading by size of effect was chosen after seeing the data.
- We did not look at which edges took over the deleted edges' work. "The rest of the circuit
  took over" is inferred from losses.

## Terms (tap-to-define on the page)

- circuit
- edge
- pruning, and active versus dangling edges
- IOI (indirect object identification)
- logit difference
- faithfulness
- EAP-IG and its attribution score
- MIB
- warm start (starting circuit)
- swap (mutation), with its removal and addition
- generation
- kept (accepted) swap
- replayable
- strict reversal
- standard error
- rank correlation
- distance d
- epistasis (sign and magnitude)
- name mover and negative name mover heads
- query (an attention head's input)

## Method, behind a fold

- **Settings:** the paper's Algorithm 1 and Table 2 (5 children, 800 generations, swap
  probability 0.7, attribution-weighted proposals half the time, 1,000 training prompts).
- **Starting circuit:** MIB's EAP-IG-inputs settings.
- **Revisions:** data `mib-bench/ioi` at revision e5f3468…; model `gpt2` at 607a30d….
- **Patch:** the vendored code's device patch.
- **Deviations:** the paper's list, from `NOTEBOOK.md`.
- **Timings:** from `results/events.jsonl`.

## Still to decide

1. **The look.** Three directions, each worked out from a real process in the paper's own
   field, genetics. One sample page with all three, to pick from:
   - **A · Gel on a lightbox.** A black ground with glowing bands, each swap a lane: its effect
     at the start and where kept as two bands, and a ladder in every lane as the scale.
   - **B · The fly-room cross ledger.** Dark index-card stock ruled in pale ink, one row per
     swap, written like a breeding record: parent circuit × swap → offspring loss.
   - **C · A survey of the fitness landscape.** A night relief map, with the search drawn as a
     trail of survey points from the starting circuit down into the basin. Every map carries a
     scale and a north arrow.
2. **When to publish.** Either build and publish privately now with a "seeds running" note, or
   publish after the seeds land tomorrow morning, so the central number isn't one seed. The
   public steps (repo, Open Concept Lab, the post) each wait for an OK either way.
