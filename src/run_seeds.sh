#!/bin/sh
# Card E-005: seeds 1 and 2, one after the other, each followed by the E-001..E-004 analyses.
# Run from the project root. Each step logs to results/<step>_seed<N>.log; a failed step does
# not stop the chain.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
for s in 1 2; do
  echo "$(date '+%F %T') seed $s: search, replay, held-out"
  $PY -u src/run_card.py --seed $s > results/run_seed$s.log 2>&1
  echo "$(date '+%F %T') seed $s: wiring split"
  $PY -u src/explain_reversals.py --seed $s > results/reversal_wiring_seed$s.log 2>&1
  echo "$(date '+%F %T') seed $s: removal/addition split of reversals"
  $PY -u src/split_reversals.py --seed $s > results/split_reversals_seed$s.log 2>&1
  echo "$(date '+%F %T') seed $s: removal/addition split of all swaps"
  $PY -u src/split_all_swaps.py --seed $s > results/split_all_swaps_seed$s.log 2>&1
  echo "$(date '+%F %T') seed $s: score signs of early deletions"
  $PY -u src/deleted_edge_signs.py --seed $s > results/deleted_edge_signs_seed$s.log 2>&1
done
echo "$(date '+%F %T') done"
