# Checking "Evolutionary Search for Epistatic Circuits in LLMs" on GPT-2

Chawla, Boccarella and Lovato ([arXiv 2612.35760](https://arxiv.org/abs/2612.35760), 21 December 2026) refine
attribution circuits with an evolutionary search that swaps edges one at a time. They then replay each swap the
search kept on the circuit it started from, find that some make it worse, and conclude that "edges therefore do not
have context-free values". They measure that only in Qwen-2.5-0.5B. This repository runs the same search and the
same replay on GPT-2 small (the IOI task, MIB's benchmark, circuits of 162 edges, 0.5% of the model), three seeds.

https://github.com/user-attachments/assets/ee07b7a7-9b87-45c1-aaf2-c8c2f6fc07c4

What it found:

- **The search reproduces.** Held-out faithfulness rises from 0.525 to 0.911, 0.929 and 0.925 (the paper: 0.53 to
  0.90–0.94).
- **The reversals are there, and more of them.** 81 of the 197 swaps that can be replayed make the starting circuit
  worse by more than two standard errors, 41%, against the paper's 24 of 167 (14%) in Qwen.
- **They are mostly deletions.** In 62 of the 81, removing the edges does the damage at the start, and each of those
  removals was nearly free where the search made it.
- **Most of the reversal comes from the loss.** The paper's loss is the gap between the circuit's logit difference
  and the full model's, taken without its sign. The starting circuit gives too little logit difference on 91% of
  prompts, every one of the 81 swaps lowers it on average, and one early swap (a cut of head 10.7, a negative name
  mover) brings the circuit level with the full model. Moving each swap's own effect at the start to the circuit where
  it was kept reproduces 90% of the reversal; measured the other way round, 61%.

The page: [Open Concept Lab](https://rubix982.github.io/open-concept-lab/demos/epistatic-circuits-check/index.html).

## How the work was kept

Each question was written down before it ran, with what each answer would mean (`CARD.md`, cards E-001 to E-009),
and each test's expectation was written before its result (`EXPECTATIONS.md`; the file's SHA-256 at the times it was fingerprinted is
in `results/events.jsonl`). `NOTEBOOK.md` keeps what was observed apart from what was concluded, in the order it
happened, including the claims that had to be corrected. `threads.md` lists the questions still open.

## The checks

| Script | What it does | Writes |
|---|---|---|
| `src/attribute_warm_start.py` | EAP-IG edge scores with MIB's settings; the top 162 are the starting circuit | `results/eap_ig_inputs_gpt2_ioi.json` |
| `src/check_fast_eval.py` | Checks the fast scorer against MIB's `evaluate_graph`, prompt by prompt | `results/check_fast_eval*.json` |
| `src/run_card.py --seed N` | The search (800 generations), the replay of every kept swap on the start, the held-out test | `results/run_seedN.json` |
| `src/explain_reversals.py --seed N` | Sets apart swaps that change the same edges in both circuits | `results/reversal_wiring_seedN.json` |
| `src/split_reversals.py --seed N` | Splits each reversal into its removal and its addition (E-002) | `results/split_reversals_seedN.json` |
| `src/split_all_swaps.py --seed N` | The same split for every kept swap (E-003) | `results/split_all_swaps_seedN.json` |
| `src/deleted_edge_signs.py --seed N` | The attribution-score signs of the edges deleted early (E-004) | `results/deleted_edge_signs_seedN.json` |
| `src/near_start_split.py` | Near-start agreement on either side of seed 0's swap 7 (E-006) | `results/near_start_split_seed0.json` |
| `src/switch_off.py` | When each reversed deletion stopped costing, along seed 0's path (E-007) | `results/switch_off_seed0.json` |
| `src/edge_along_path.py` | The value of head 10.7's two lines along each seed's path (E-008) | `results/edge_along_path.json` |
| `src/loss_or_model.py` | Splits each reversal into the part the loss explains and the rest (E-009) | `results/loss_or_model.json` |
| `src/signed_ranking.py` | Whether a ranking made once at the start, on each swap's per-prompt effect, predicts its gain where kept (E-010) | `results/signed_ranking.json` |
| `src/score_test11.py` | Scores Test 11's three predictions on every seed | `results/test11.json` |
| `src/paths_to_107.py` | Which deletions timed by E-007 have a path into head 10.7 before swap 7 | `results/paths_to_107_seed0.json` |
| `src/collect_metadata.py` | Versions, revisions, file fingerprints and the event log in one file | `results/metadata.json` |
| `src/log_event.py` | Adds one event to the log with the time from the clock (and, for expectations, the file's hash), and prints the same stamp for the card | `results/events.jsonl` |
| `writeup/page/build.py` | Builds the page from the results files, checking the paper's quotes against its text | `writeup/page/index.html` |
| `writeup/video/data.py` | The video's data: the 1,000 sentences around the full model's answer for the circuits it shows, the sentence it follows, and GPT-2 small's graph (which node each of the 32,491 connections runs from and to) for the 3D model | `writeup/video/data.js` |
| `writeup/video/make.sh` | Films the video (`index.html`), tall and wide, with patternbook's checks (including its plain-story check of the narration), its poster frames, and a copy under GitHub's 10 MB upload limit for the README | `writeup/video/out/` |

`writeup/video/` also holds copies of patternbook's video helpers (`timeline.js`, `strip.js`, `scene3d.js`) and of
three.js (`three.js`, MIT, `three.LICENSE`), which `make.sh` refreshes, so the page opens on its own; and its fonts,
with their OFL licences.

`src/aes.py` is the search, `src/fast_eval.py` the scorer,
`src/setup_model.py` the model and data as MIB sets them up. `writeup/DRAFT.md` is the first draft, written from seed
0 alone, before the later cards changed the story.

Nothing here costs money or needs an account.

## Running it

Python 3.12. MIB's circuit code and EAP-IG are not on PyPI; clone them at the revisions used here, apply the device
patch (EAP-IG hard-codes `cuda`), and install both:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/hannamw/MIB-circuit-track vendor/MIB-circuit-track
git -C vendor/MIB-circuit-track checkout b759df34433c9e31043ba9e02908ce0bf20e894f
git -C vendor/MIB-circuit-track submodule update --init      # EAP-IG at 7af394a
git -C vendor/MIB-circuit-track/EAP-IG apply ../../../patches/vendor-eap-ig-device.patch
pip install ./vendor/MIB-circuit-track/EAP-IG ./vendor/MIB-circuit-track

```

Then everything else is one pipeline (the `Makefile`), which builds what is missing or out of date:

```sh
make results       # every results file: the attribution (about 25 minutes), the three searches (about 4 hours each
                   # on a laptop CPU), and the analyses (minutes each)
make page          # writeup/page/index.html; needs paper/2612.35760.txt, a pdftotext copy of the arXiv PDF
make video PATTERNBOOK=/path/to/patternbook   # the video, tall and wide, filmed and checked (needs node, ffmpeg)
make metadata      # results/metadata.json: versions, revisions, fingerprints and the timestamped events
```

A search or analysis result is a record of a run: `make` builds it when it is missing, never because its script
changed, so an edit can't start a 4-hour search. To rerun one on purpose: `make -B results/<file>`. The page, the
video's data and the metadata are rebuilt whenever what they read changes. Every number on the page is read from a
results file by `writeup/page/build.py`, and every number in the video by `writeup/video/data.py`.

## Known limits

- One model, task and budget. The paper's epistasis numbers are for Qwen-2.5-0.5B at 0.1%; whether its reversals
  come from the loss the same way is not tested here.
- The loss-or-swap split depends on its order (90% one way, 61% the other) and covers the 81 strict reversals only.
- The scorer is this repository's own, checked equal to MIB's to within 3e-5 on 10 circuits; runs are on a CPU in
  float32.
- The paper's PDF is not included; `build.py` reads a text copy from `paper/`, which is ignored by git.

## Licence

The code is MIT. MIB's circuit track and EAP-IG keep their own licences and are not included.
