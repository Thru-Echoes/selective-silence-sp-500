# Metrics catalog

`metrics_catalog.json` — every metric, statistic, and paired comparison from
the benchmark and projection-head artifacts, as one validated, versioned
file: 56 recipes (exact calculation definitions with implementation pointers
and the defaults that move each number), per-cell metric records with
provenance status, and Wilcoxon/Holm/effect-size comparison records.

Built by `REAP/scripts/build_metrics_catalog.py` (fail-closed: missing
expected artifacts or unknown metric names stop the build). Regenerate:

```bash
cd ../REAP && python scripts/build_metrics_catalog.py
```

Read it with the typed loader (validation included):

```python
from reap.metrics_catalog import read_metrics_catalog, get_catalog_records
catalog = read_metrics_catalog("results/metrics_catalog/metrics_catalog.json")
get_catalog_records(catalog, dataset="korean_forest", method="reap", seed_set="A")
```

Rules: quote no value without its recipe; two values may be compared only
under the same `recipe_id`; `provenance_status` below `bundle-backed` means
more work before publication. Not yet cataloged (extend the builder):
cross-source A1/A2/A3, OOS-demo probe metrics, common-space silhouette, the
20NG OOS-bridge trees. Plain-language per-corpus summaries:
`docs/usable_numbers_korean_forest.md`, `docs/usable_numbers_ai_art.md`.
