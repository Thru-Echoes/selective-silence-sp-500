#!/bin/bash
# A reference map formed from presidential environmental statements (speech and written text) in
# the environmental-language sample (floor tranche, codebook env-concepts-v3.1; subjects climate and
# other environmental), at 750 passages per source and subject (the full-size rule of the case-3
# maps), with company language (calls and reports) projected into it as the out-of-sample data and
# the presidential passages not in the map kept as a validation set. The parameter search follows a
# winner past the grid's edge. The background comparison is loosened until each presidential source
# keeps at least 75% of its own map passages. EXPLORATORY.
#
# Run from anywhere, in the `reap` environment, with REAP_DATA (the local data folder) set. No step
# calls a paid service. Each step stops the chain when it fails; to resume, pass the step to start
# from as the first argument. Nothing is committed.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${REAP_DATA:?set REAP_DATA to the local data folder}"
export KMP_DUPLICATE_LIB_OK=TRUE
LOG="$REAP_DATA/case3_rebuild/env_pres_only_map_chain.log"
SM=results/corporate_presidential/case3_rebuild/speech_map
MAP=env_pres_only_centred
step() { echo "=== $(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
# Optional first argument: the step to start from (default 1), to resume after a failure.
FROM="${1:-1}"
at() { (( FROM <= $1 )); }
run() { step "$*"; python "$@" >> "$LOG" 2>&1; }

if at 1; then
# 1. The map's sample (750 per kind of speech and subject), its vectors, and the centred variant.
run scripts/run_case3_rebuild.py map-sample --name env_pres_only --labels env_pres_only --per-cell 750
run scripts/run_case3_rebuild.py map-embed --name env_pres_only
run scripts/run_case3_rebuild.py map-centre --name $MAP --source env_pres_only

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
# 3. The search on the full grid. Beside it: the placement pool, and the vectors of the pool
#    (the only writer of the vector cache while the search runs).
step "search started beside the placement pool and its vectors"
python scripts/run_case3_rebuild.py map-auto --name $MAP --grid full --workers 4 > "$REAP_DATA/case3_rebuild/speech_map/$MAP/auto.out" 2>&1 &
SEARCH=$!
run scripts/run_case3_placement.py pool --name $MAP --tag $MAP --labels env_pres_only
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
wait $SEARCH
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
# 5. Placement of every out-of-sample passage with the background comparison.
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
