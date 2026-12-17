#!/bin/bash
# The steps that take the case-3 rebuild from the extended passage table to a new centred speech
# map on 430 companies and the placement of every eligible passage, in the order they were run.
# EXPLORATORY. Plan: docs/2026-11-21-case3-extended-map-plan.md.
#
# Run from anywhere, in the `reap` environment, with REAP_DATA (the local data folder) and
# REAP_ENV_FILE (the file that holds the OpenAI key) set. The label step calls a paid service; it
# skips passages already labelled, so it can be run again after an interruption. To resume after
# a failure, comment out the steps that are done. Nothing is committed by this script.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${REAP_DATA:?set REAP_DATA to the local data folder}"
: "${REAP_ENV_FILE:?set REAP_ENV_FILE to the file that holds the OpenAI key}"
export KMP_DUPLICATE_LIB_OK=TRUE
LOG="$REAP_DATA/case3_rebuild/extended_chain.log"
SM=results/corporate_presidential/case3_rebuild/speech_map
step() { echo "=== $(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
run() { step "$*"; python "$@" >> "$LOG" 2>&1; }
missing() {   # passages the labelling design selects that have no label yet
python - <<'PY'
import sys
sys.path.insert(0, "scripts")
import run_case3_rebuild as rb
sel = rb.get_design_selection(rb.get_table())
print(int((~sel["id"].isin(list(rb.get_stored_labels(*rb.PRODUCTION)))).sum()))
PY
}

# 1. Labels for every passage the design selects on the extended table; a failed request is taken
#    up by the next pass. Stop unless nothing is left: later steps must not see partial labels.
for pass in 1 2 3; do
  [ "$(missing)" -eq 0 ] && break
  run scripts/run_case3_rebuild.py label --select design --workers 24
done
left=$(missing)
step "passages still unlabelled: $left"
[ "$left" -eq 0 ] || { step "stopping: the label run is not complete"; exit 4; }

# 2. Counts over all companies, and the new map's sample (750 per kind of speech and subject).
run scripts/run_case3_rebuild.py counts
run scripts/run_case3_rebuild.py map-sample --name extended --labels production --per-cell 750
run scripts/run_case3_rebuild.py map-embed --name extended
run scripts/run_case3_rebuild.py map-centre --name extended_centred --source extended

# 3. Pilot of three settings; the search goes ahead only if no setting takes over 20 minutes.
run scripts/run_case3_rebuild.py map-search --name extended_centred --round pilot --draw 1 --limit 3 --workers 3 --grid narrow
python - <<'PY' >> "$LOG" 2>&1
import json, sys
rows = [json.loads(l) for l in open("results/corporate_presidential/case3_rebuild/speech_map/extended_centred/search_pilot.jsonl")]
print("pilot seconds per setting:", [r["seconds"] for r in rows])
sys.exit(0 if max(r["seconds"] for r in rows) <= 1200 else 3)
PY

# 4. The narrowed search, with the placement of all companies on the first build's centred map
#    running beside it (only the placement writes the vector cache during the search).
step "search started beside the placement on the first build's map"
python scripts/run_case3_rebuild.py map-auto --name extended_centred --grid narrow --workers 4 > "$REAP_DATA/case3_rebuild/speech_map/extended_centred/auto.out" 2>&1 &
SEARCH=$!
for s in pool place tables; do run scripts/run_case3_placement.py $s --name speech_centred --tag speech_centred_430; done
wait $SEARCH
step "search done"

# 5. The new map: picture, both cluster versions, cluster make-up. cluster-rules writes one combined
#    file per call; the combined file of the first build's two maps is kept as it is.
run scripts/run_case3_rebuild.py map-figure --name extended_centred
cp $SM/cluster_rules.json $SM/cluster_rules.first_build.json.keep; cp $SM/cluster_rules.png $SM/cluster_rules.first_build.png.keep
run scripts/run_case3_rebuild.py cluster-rules --names extended_centred
mv $SM/cluster_rules.json $SM/extended_centred/cluster_rules.json; mv $SM/cluster_rules.png $SM/extended_centred/cluster_rules.png
mv $SM/cluster_rules.first_build.json.keep $SM/cluster_rules.json; mv $SM/cluster_rules.first_build.png.keep $SM/cluster_rules.png
run scripts/run_case3_rebuild.py cluster-profile --names extended_centred

# 6. Placement of every eligible passage on the new map, with the background comparison.
for s in pool place tables; do run scripts/run_case3_placement.py $s --name extended_centred --tag extended_centred; done
step "chain finished"
