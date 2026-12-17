#!/bin/bash
# Extends the sustainability reports of case 3 from the first build's 100 companies to every company
# in use, and redoes what depends on them. EXPLORATORY. Run after run_case3_extended_chain.sh has
# finished: the table is rebuilt first, and until its new report passages are labelled, steps that
# need complete labels stop.
#
# Run in the `reap` environment with REAP_DATA and REAP_ENV_FILE set. The label step calls a paid
# service and skips passages already labelled. Nothing is committed by this script.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${REAP_DATA:?set REAP_DATA to the local data folder}"
: "${REAP_ENV_FILE:?set REAP_ENV_FILE to the file that holds the OpenAI key}"
export KMP_DUPLICATE_LIB_OK=TRUE
LOG="$REAP_DATA/case3_rebuild/reports_chain.log"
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

# 1. The table with the calls of all companies in use and the reports of all of them.
run scripts/run_case3_rebuild.py table --extended --all-reports

# 2. Labels for the new report passages, at the rates the design has for reports.
step "passages to label: $(missing)"
for pass in 1 2 3; do
  [ "$(missing)" -eq 0 ] && break
  run scripts/run_case3_rebuild.py label --select design --workers 24
done
left=$(missing)
step "passages still unlabelled: $left"
[ "$left" -eq 0 ] || { step "stopping: the label run is not complete"; exit 4; }

# 3. Counts and the record of topic counts over the wider report set.
run scripts/run_case3_rebuild.py counts
run scripts/run_case3_rebuild.py metrics

# 4. Placement of every eligible passage again on the new centred map, now with the reports of all
#    companies (only if that map exists).
if [ -f results/corporate_presidential/case3_rebuild/speech_map/extended_centred/cluster_profile.json ]; then
  for s in pool place tables; do run scripts/run_case3_placement.py $s --name extended_centred --tag extended_centred; done
fi
step "reports chain finished"
