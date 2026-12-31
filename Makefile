# The whole check as one pipeline, from the attribution scores to the page and the video. `make` builds what is missing
# or out of date; `make -j1` is assumed (the scorer uses every core).
#
#   make            results, the page and the video's data
#   make results    every results file (searches about 4 hours a seed on a laptop CPU; the rest minutes)
#   make page       writeup/page/index.html (needs paper/2612.35760.txt, a pdftotext copy of the arXiv PDF)
#   make video PATTERNBOOK=/path/to/patternbook    films the video, tall and wide, and checks it
#   make metadata   results/metadata.json: versions, revisions, fingerprints and events
#
# A search or analysis result is a record of a run. It is built when it is missing, never because its script changed
# (an edit must not start a 4-hour search unasked): rebuild one on purpose with `make -B results/<file>`.
# The page, the video's data and the metadata are rebuilt whenever what they read changes.

PY := .venv/bin/python
R := results
SEEDS := 0 1 2
PATTERNBOOK ?= ../patternbook

per_seed = run_seed reversal_wiring_seed split_reversals_seed split_all_swaps_seed deleted_edge_signs_seed
RESULTS := $(R)/eap_ig_inputs_gpt2_ioi.json $(R)/check_fast_eval.json \
	$(foreach s,$(SEEDS),$(foreach f,$(per_seed),$(R)/$(f)$(s).json)) \
	$(R)/near_start_split_seed0.json $(R)/switch_off_seed0.json $(R)/edge_along_path.json \
	$(R)/loss_or_model.json $(R)/signed_ranking.json $(R)/test11.json $(R)/paths_to_107_seed0.json

.PHONY: all results page video metadata
all: results page writeup/video/data.js
results: $(RESULTS)
page: writeup/page/index.html
metadata: $(R)/metadata.json

# ---- runs: built only when missing (order-only prerequisites) ----
$(R)/eap_ig_inputs_gpt2_ioi.json: | src/attribute_warm_start.py
	$(PY) -u src/attribute_warm_start.py > $(R)/attribute_warm_start.log 2>&1
$(R)/check_fast_eval.json: | src/check_fast_eval.py
	$(PY) -u src/check_fast_eval.py > $(R)/check_fast_eval.log 2>&1
$(R)/run_seed%.json: | $(R)/eap_ig_inputs_gpt2_ioi.json
	$(PY) -u src/run_card.py --seed $* > $(R)/run_seed$*.log 2>&1
$(R)/reversal_wiring_seed%.json: | $(R)/run_seed%.json
	$(PY) -u src/explain_reversals.py --seed $* > $(R)/reversal_wiring_seed$*.log 2>&1
$(R)/split_reversals_seed%.json: | $(R)/run_seed%.json
	$(PY) -u src/split_reversals.py --seed $* > $(R)/split_reversals_seed$*.log 2>&1
$(R)/split_all_swaps_seed%.json: | $(R)/run_seed%.json
	$(PY) -u src/split_all_swaps.py --seed $* > $(R)/split_all_swaps_seed$*.log 2>&1
$(R)/deleted_edge_signs_seed%.json: | $(R)/run_seed%.json
	$(PY) -u src/deleted_edge_signs.py --seed $* > $(R)/deleted_edge_signs_seed$*.log 2>&1
$(R)/near_start_split_seed0.json: | $(R)/run_seed0.json
	$(PY) -u src/near_start_split.py --seed 0 > $(R)/near_start_split_seed0.log 2>&1
$(R)/switch_off_seed0.json: | $(R)/run_seed0.json
	$(PY) -u src/switch_off.py --seed 0 > $(R)/switch_off_seed0.log 2>&1
$(R)/edge_along_path.json: | $(foreach s,$(SEEDS),$(R)/run_seed$(s).json)
	$(PY) -u src/edge_along_path.py > $(R)/edge_along_path.log 2>&1
$(R)/loss_or_model.json: | $(foreach s,$(SEEDS),$(R)/run_seed$(s).json $(R)/split_reversals_seed$(s).json)
	$(PY) -u src/loss_or_model.py > $(R)/loss_or_model.log 2>&1
$(R)/signed_ranking.json: | $(foreach s,$(SEEDS),$(R)/run_seed$(s).json)
	$(PY) -u src/signed_ranking.py > $(R)/signed_ranking.log 2>&1

# ---- derived: rebuilt whenever what they read changes (seconds) ----
$(R)/test11.json: src/score_test11.py $(foreach s,$(SEEDS),$(R)/run_seed$(s).json $(R)/split_all_swaps_seed$(s).json $(R)/deleted_edge_signs_seed$(s).json)
	$(PY) src/score_test11.py
$(R)/paths_to_107_seed0.json: src/paths_to_107.py $(R)/run_seed0.json $(R)/switch_off_seed0.json
	$(PY) src/paths_to_107.py
writeup/page/index.html: writeup/page/build.py writeup/page/template.html $(RESULTS) paper/2612.35760.txt EXPECTATIONS.md $(R)/events.jsonl
	$(PY) writeup/page/build.py
writeup/video/data.js: writeup/video/data.py $(R)/loss_or_model.json $(R)/run_seed0.json $(foreach s,$(SEEDS),$(R)/run_seed$(s).json)
	$(PY) writeup/video/data.py
video: writeup/video/data.js
	writeup/video/make.sh $(PATTERNBOOK) both
$(R)/metadata.json: src/collect_metadata.py $(R)/events.jsonl $(RESULTS)
	$(PY) src/collect_metadata.py
