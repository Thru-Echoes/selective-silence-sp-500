#!/usr/bin/env bash
# A reference map formed from presidential environmental statements (speech and written text) of the
# environmental-language sample, each passage cut to its environmental unit (codebook env-unit-v1:
# the environmental sentences and one sentence on each side; boilerplate and passages with no
# environmental sentence left out), with company language projected into it as the out-of-sample
# data. Two variants, run side by side and compared (docs/2026-11-23-case3-analysis-on-final-maps.md):
#   env_pres_unit       the map is formed from every unit, passing mentions included;
#   env_pres_unit_core  the map is formed from central and partial units only.
# Passing mentions are placed under both. The parameter search follows the full-size rule of the
# case-3 maps (pilot, then the full grid); the off-subject rule keeps at least 75% of the map's own
# passages; controls and background are cut to the length of the units. EXPLORATORY.
#
# Usage: run_case3_env_pres_unit_chain.sh <env_pres_unit|env_pres_unit_core> [first step] [last step]
# Steps 1 to 4 need only the presidential units; step 5 on needs the company units too. No step
# calls a paid service. Each step stops the chain when it fails. Nothing is committed.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${REAP_DATA:?set REAP_DATA to the local data folder}"
export KMP_DUPLICATE_LIB_OK=TRUE
SCOPE="${1:?give the scope: env_pres_unit or env_pres_unit_core}"
FROM="${2:-1}"
TO="${3:-99}"  # last step to run; steps 1 and 4 write shared files, so two chains never run them at once
MAP=${SCOPE}_centred
LOG="$REAP_DATA/case3_rebuild/${SCOPE}_map_chain.log"
SM=results/corporate_presidential/case3_rebuild/speech_map
step() { echo "=== $(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
at() { (( FROM <= $1 && $1 <= TO )); }
run() { step "$*"; python "$@" >> "$LOG" 2>&1 || { step "FAILED: $*"; exit 1; }; }  # explicit, since set -e does not hold when the chain is called inside && or ||

if at 1; then
# 1. The map's sample (750 per kind of speech and subject), its vectors, and the centred variant.
run scripts/run_case3_rebuild.py map-sample --name $SCOPE --labels $SCOPE --per-cell 750
run scripts/run_case3_rebuild.py map-embed --name $SCOPE
run scripts/run_case3_rebuild.py map-centre --name $MAP --source $SCOPE

fi

if at 2; then
# 2. Pilot of three settings; the search goes ahead only if no setting takes over 20 minutes.
run scripts/run_case3_rebuild.py map-search --name $MAP --round pilot --draw 1 --limit 3 --workers 3 --grid full
python - <<PY >> "$LOG" 2>&1
import json, sys
rows = [json.loads(l) for l in open("$SM/$MAP/search_pilot.jsonl")]
print("pilot seconds per setting:", [r["seconds"] for r in rows])
sys.exit(0 if max(r["seconds"] for r in rows) <= 1200 else 3)
PY

fi

if at 3; then
# 3. The search on the full grid.
step "search started"
python scripts/run_case3_rebuild.py map-auto --name $MAP --grid full --workers ${WORKERS:-4} > "$REAP_DATA/case3_rebuild/speech_map/$MAP/auto.out" 2>&1
step "search done"

fi

if at 4; then
# 4. The map: picture, both cluster versions, finer cuts, cluster make-up. cluster-rules writes one
#    combined file per call; the combined file of the first build's maps is kept as it is.
run scripts/run_case3_rebuild.py map-figure --name $MAP
cp $SM/cluster_rules.json $SM/cluster_rules.first_build.json.keep; cp $SM/cluster_rules.png $SM/cluster_rules.first_build.png.keep
run scripts/run_case3_rebuild.py cluster-rules --names $MAP
mv $SM/cluster_rules.json $SM/$MAP/cluster_rules.json; mv $SM/cluster_rules.png $SM/$MAP/cluster_rules.png
mv $SM/cluster_rules.first_build.json.keep $SM/cluster_rules.json; mv $SM/cluster_rules.first_build.png.keep $SM/cluster_rules.png
run scripts/run_case3_rebuild.py cluster-finer --name $MAP
run scripts/run_case3_rebuild.py cluster-profile --names $MAP

fi

if at 5; then
# 5. The placement pool (company units must be coded), its vectors, and the placement of every
#    out-of-sample passage with the background comparison.
run scripts/run_case3_placement.py pool --name $MAP --tag $MAP --labels $SCOPE
step "vectors of the placement pool"
python - >> "$LOG" 2>&1 <<PY
import sys
sys.path.insert(0, "scripts")
import pandas as pd
import run_case3_rebuild as rb
p = pd.read_parquet(rb._dd("placement", "$MAP") / "passages.parquet")
_, facts = rb.get_vectors(rb._dd("speech_map", "_vectors"), "e5_large_v2", list(p["id"]), list(p["text"]))
print("placement vectors ready:", facts)
PY
run scripts/run_case3_placement.py place --name $MAP --tag $MAP --keep-reference 0.75
run scripts/run_case3_placement.py tables --name $MAP --tag $MAP

fi

if at 6; then
# 6. Projection head: the held-out check of every method side by side, then every head trained on
#    the whole map and the pool placed under each head and the neighbour rule.
run scripts/run_case3_head.py check --name $MAP --pilot
step "held-out check, methods side by side"
pids=()
for m in reap_128_64_d0.3 reap_512_128_d0.3 reap_512_128_d0.1 reap_1024_256_d0.1 linear neighbour; do
  python scripts/run_case3_head.py check --name $MAP --method $m --threads 2 >> "$LOG" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
run scripts/run_case3_head.py check --name $MAP
step "heads trained on the whole map, side by side"
pids=()
for m in reap_128_64_d0.3 reap_512_128_d0.3 reap_512_128_d0.1 reap_1024_256_d0.1; do
  python scripts/run_case3_head.py project --name $MAP --method $m --threads 2 >> "$LOG" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
run scripts/run_case3_head.py project --name $MAP
run scripts/run_case3_head.py figure --name $MAP
run scripts/run_case3_head.py bundle --name $MAP

fi

if at 7; then
# 7. Pictures and review sheets by pairing of cut and rule.
for s in place figure sheets; do run scripts/run_case3_review.py $s --name $MAP; done
fi

step "chain finished"
