# Figure 2.1: the REAP pipeline

Source for Figure 2.1 of Chapter 2. The rendered figure,
`manuscript/figures/chapter2/fig2-1-reap-pipeline.{png,pdf,svg}`, is drawn by
`scripts/run_chapter2_figures.py` (function `set_figure_pipeline`) in the
Chapter 1 style. This file states the same structure in Mermaid; if the two
ever differ, the script is the figure.

The figure holds no result and no number.

```mermaid
flowchart LR
    subgraph R["Building the reference"]
        P1["Passages<br/>reference corpus"] --> E1["Encoder<br/>one vector each"]
        E1 --> U["UMAP<br/>S layouts, one per seed"]
        U --> D["Distances<br/>averaged over runs"]
        D --> F["Final UMAP<br/>one map from the average"]
        F --> C["Clusters<br/>K by a stated rule"]
    end
    subgraph S["Placing a second source"]
        P2["Passages<br/>second source"] --> E2["Encoder<br/>the same one"]
        E2 --> H["Projection head<br/>vector to position"]
        H --> PL["Placed<br/>a point on the map"]
        PL --> CF["Coverage filter<br/>covered or not"]
        CF --> K["Kept"]
        CF --> FL["Flagged"]
    end
    C -- trains --> H
    C -- sets the threshold --> CF
```

The reference map does not move when a second source is placed on it.
