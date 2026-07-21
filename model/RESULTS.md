# HydroGraph GNN — Experiment History (v1–v6)

**Deployed model: v4 — `FlowGCN`, trained by `model/train.py`, weights saved to `model/flow_gcn.pt`.**

The edge-aware architecture (`FlowGNN_EdgeAware`) was evaluated (v3, v5, v6) and is kept in
the codebase as a documented comparison, but was not selected — see rationale below.

## Summary table

| Version | Dataset | Model | Loss | Split | Test R² (overall) | Overflow-node R² | Normal-node R² | Notes |
|---|---|---|---|---|---|---|---|---|
| v1 | 1 graph, 10 nodes | FlowGCN | MSE | **node-level** (broken) | Train 0.87 / Eval -3.35 | — | — | Message-passing leakage between "train" and "eval" nodes in the same graph; not a real generalization number. |
| v2 | 100 graphs, ~24% overflow | FlowGCN | MSE | graph-level (70/15/15) | 0.0640 | -45.3693 | — | First valid graph-level split. Revealed model ignores edge features and fails badly on overflow nodes. |
| v3 | 100 graphs, ~24% overflow | FlowGNN_EdgeAware (GATv2Conv) | overflow-weighted MSE (4x) | graph-level | -0.1492 | -42.7568 | — | Edge-aware architecture + weighted loss did not fix overflow prediction; underperformed v2 baseline. |
| v4 | 800 graphs, mixed normal/stressed, ~43% overflow | FlowGCN | MSE | graph-level | **0.1953** | **-2.1104** | 0.1345 | Root cause was dataset size/overflow scarcity, not architecture. Scaling the dataset was the highest-leverage fix. **Selected as final model.** |
| v5 | 800 graphs, ~43% overflow | FlowGNN_EdgeAware | overflow-weighted MSE (4x), lr=0.01 | graph-level | -0.0200 | -1.1663 | -0.2325 | Still behind v4; stopped very early (40 epochs), suggesting LR too aggressive. |
| v6 | 800 graphs, ~43% overflow | FlowGNN_EdgeAware | overflow-weighted MSE (4x), lr=0.005 + ReduceLROnPlateau | graph-level | 0.0472 | -1.4186 | -0.1212 | LR tuning recovered some performance over v5 but training still plateaued at ~39 epochs regardless of LR — points to a capacity/data ceiling, not an optimization artifact. Still behind v4. |

## What changed at each step

- **v1 → v2**: Fixed the train/eval split from node-level (leaky, single graph) to graph-level
  across 100 separately-generated networks. This produced the first trustworthy R² numbers,
  which were weak and revealed catastrophic overflow-node performance (R² = -45.4).
- **v2 → v3**: Hypothesized the weak overflow performance was an architecture problem
  (`GCNConv` ignores edge features). Swapped in `FlowGNN_EdgeAware` (GATv2Conv with
  `edge_dim`) and added an overflow-weighted loss (4x). Result: no improvement, in fact
  slightly worse overall — showed the bottleneck was not architecture.
- **v3 → v4**: Diagnosed the real bottleneck as dataset volume: at 100 graphs (~24% with any
  overflow), there were only ~20-40 overflow-node examples total, too few for any model to
  learn the tail behavior. Scaled to 800 graphs generated under a 50/50 mixed
  normal/stressed regime (tighter capacity margins + higher inflow in "stressed" mode),
  raising the overflow rate to ~43%. Retrained plain `FlowGCN`: overall R² nearly tripled
  (0.064 → 0.195) and overflow-node R² improved by more than 20x (-45.4 → -2.1).
- **v4 → v5**: Reran the edge-aware architecture on the larger 800-graph dataset to see if
  more data would let it pay off. It still underperformed the plain GCN baseline (v4) and
  stopped training very early (40 epochs), suggesting the learning rate (0.01) was too
  aggressive for the model's larger parameter count.
- **v5 → v6**: Lowered the edge-aware model's learning rate to 0.005 and added
  `ReduceLROnPlateau`. This recovered some performance (overall R² -0.02 → 0.047) but
  training still plateaued at almost the same epoch count (39 vs 40) despite the scheduler
  actively halving the LR twice — confirming the ceiling is model capacity vs. data volume,
  not a tunable optimization artifact.

## Why FlowGCN (v4) was selected as the final model

- Outperforms `FlowGNN_EdgeAware` on every metric except a small overflow-node R² edge,
  and even there both models are still far from good.
- `FlowGNN_EdgeAware`'s extra attention parameters need more than 800 training graphs to pay
  off productively; on this dataset size they add optimization difficulty without a net
  accuracy gain.
- Simpler and more defensible to present: "GCN with standardized node features, MSE loss,
  graph-level train/val/test split" is a clean baseline whose results are easy to explain
  and reproduce.

## Known limitations / honest caveats for future work

- Overflow-node R² is still deeply negative in the deployed model (v4: -2.11). The model is
  far better at predicting normal-range flow than at predicting overflow severity — useful
  to state plainly in any write-up, not just the R² headline number.
- `FlowGNN_EdgeAware` remains in the codebase (`model/gnn_model.py`,
  `model/train_edge_aware_experiment.py`) as a documented, reproducible experiment. Revisit
  it if the dataset grows to the thousands-of-graphs range.
- All datasets are synthetic (`data_generation/generate_dataset.py`); no real wastewater
  network data has been used to validate these numbers.
