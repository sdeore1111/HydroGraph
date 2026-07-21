# HydroGraph

A Graph Neural Network system for predicting flow distribution and overflow risk in wastewater networks.

## Problem statement

Wastewater networks are graphs: manholes (nodes) connected by gravity sewer pipes (edges), each
with physical constraints — elevation, depth, pipe slope, roughness, and per-node capacity. When
inflow at upstream nodes exceeds what downstream capacity can absorb, nodes overflow. Predicting
*where* a network will overflow under load is normally done with hand-built hydraulic simulations
or coarse heuristics (e.g. "split flow evenly downstream and hope"). This project asks whether a
GNN, trained on the network's topology and physical attributes, can learn to predict per-node flow
— and by extension overflow risk — better than a naive, capacity-blind flow split, so that flow
distribution and infrastructure investment decisions can be informed by a model instead of a rule
of thumb.

## Architecture overview

```
data_generation/          model/                      backend/                   frontend/
─────────────────         ──────────────              ────────────────           ──────────────────
generate_network.py   →   data_loader.py          →   main.py (FastAPI)      →   NetworkService
  manholes, pipes,          JSON → PyG Data              loads flow_gcn.pt          generate() / compare()
  simulate_flow()            (normalized tensors)        once at startup
       ↓                        ↓                             ↓                        ↓
generate_dataset.py   →   gnn_model.py / train.py  →   /network/generate      →   AppComponent
  800 mixed graphs          FlowGCN (deployed)            /network/predict          "Generate New Network"
  (normal + stressed)       trained, saved to             /network/compare          NetworkGraphComponent (SVG)
  → dataset.json            model/flow_gcn.pt                                       SummaryPanelComponent
```

Flow, in words: synthetic wastewater networks are generated and simulated
(`data_generation/`), used to train a GCN that predicts per-node flow rate (`model/`), served
behind a FastAPI backend that also computes a naive comparison baseline (`backend/`), and
visualized in an Angular dashboard that shows both predictions side by side (`frontend/`).

## Tech stack

- **Data generation / simulation**: Python, NetworkX, NumPy
- **GNN**: PyTorch, PyTorch Geometric (`GCNConv`, `GATv2Conv`)
- **Backend**: FastAPI, Pydantic, Uvicorn
- **Frontend**: Angular (standalone components), TypeScript, inline SVG (no charting library)

## How to run it locally

### Backend

```bash
cd backend
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch build used in development
pip install -r requirements.txt
uvicorn main:app --reload
```

Runs at `http://127.0.0.1:8000`. On startup it loads `model/flow_gcn.pt` and the training-set
normalization statistics once (not per-request). Check `http://127.0.0.1:8000/health`.

### Frontend

```bash
cd frontend
npm install
npx ng serve
```

Runs at `http://localhost:4200`, calling the backend via CORS (enabled for `localhost:4200` in
`backend/main.py`). Click "Generate New Network" to fetch a network and compare naive vs. GNN
flow predictions.

### Regenerating data / retraining

```bash
cd data_generation
python generate_dataset.py        # regenerates data_generation/dataset.json (800 mixed graphs)

cd ../model
python train.py                   # retrains FlowGCN, saves model/flow_gcn.pt
python train_edge_aware_experiment.py   # experimental edge-aware comparison, not deployed
```

## Results

Full experiment history, methodology, and rationale: [`model/RESULTS.md`](model/RESULTS.md).
**Deployed model: v4 — `FlowGCN`**, trained on an 800-graph synthetic dataset with a graph-level
70/15/15 train/val/test split.

| Version | Dataset | Model | Split | Test R² (overall) | Overflow-node R² | Notes |
|---|---|---|---|---|---|---|
| v1 | 1 graph, 10 nodes | FlowGCN | node-level (broken) | Train 0.87 / Eval -3.35 | — | Message-passing leakage; not a real number. |
| v2 | 100 graphs, ~24% overflow | FlowGCN | graph-level | 0.0640 | -45.3693 | First valid split; model ignores edge features, fails on overflow. |
| v3 | 100 graphs, ~24% overflow | FlowGNN_EdgeAware | graph-level | -0.1492 | -42.7568 | Edge-aware arch. + weighted loss didn't help; not an architecture problem. |
| **v4** | **800 graphs, mixed normal/stressed, ~43% overflow** | **FlowGCN** | **graph-level** | **0.1953** | **-2.1104** | **Deployed.** Scaling the dataset was the fix. |
| v5 | 800 graphs, ~43% overflow | FlowGNN_EdgeAware | graph-level | -0.0200 | -1.1663 | Still behind v4; stopped training very early. |
| v6 | 800 graphs, ~43% overflow | FlowGNN_EdgeAware, tuned LR | graph-level | 0.0472 | -1.4186 | LR tuning helped slightly; still behind v4. |

### Honest assessment: the deployed model currently underperforms a naive baseline on overflow prediction

This needs to be stated plainly, not buried: **v4's overflow-node R² is -2.11 — worse than just
predicting the mean flow rate for every node.** Live comparisons against `/network/compare`'s naive
baseline (even flow split, no capacity awareness) confirm this qualitatively — across 40 generated
stressed-mode networks, the naive baseline flagged at least one overflow node in ~55% of runs
(close to the ~56% true overflow rate stressed-mode networks were generated at), while the GNN
flagged overflow in only ~20-25% of runs. The GNN is measurably *more conservative* than reality,
systematically under-predicting flow at exactly the high-stakes nodes the project cares about.

**Root cause: dataset scale, not architecture.** This was diagnosed directly, not assumed —
switching to an edge-aware architecture (`FlowGNN_EdgeAware`, GATv2Conv using pipe
length/slope/roughness) and adding overflow-weighted loss (v3, v5, v6) did not fix it, and in some
configurations made overall accuracy worse. At 100 graphs, only ~20-40 overflow-node examples
existed in the entire training set — nowhere near enough for any model architecture to learn tail
behavior. Scaling to 800 graphs (v2→v4) improved overflow-node R² by more than 20x (-45.4 → -2.1),
which is strong evidence the same lever, pushed further, is the highest-leverage next step — see
below.

## What I'd do with more time/data

1. **Generate a substantially larger dataset — thousands of graphs, not hundreds.** The v2→v4
   jump (100 → 800 graphs) alone produced the single biggest accuracy improvement of the whole
   project. There's no evidence this trend has plateaued; the honest next step is more data before
   any further architecture or loss tuning.
2. **Revisit `FlowGNN_EdgeAware` once the dataset supports it.** The edge-aware architecture is
   already built, documented, and reproducible (`model/gnn_model.py`,
   `model/train_edge_aware_experiment.py`) — it just doesn't have enough training graphs yet to
   let its larger parameter count pay off. Worth re-running at 5,000+ graphs.
3. **Validate against real network data.** Every result here is on synthetic data
   (`data_generation/generate_dataset.py`'s physics-inspired but simplified flow model). Real
   sewer network data (topology + historical flow/overflow events) would be the real test of
   whether any of this generalizes beyond the simulation it was trained on.
4. **A dedicated overflow classifier**, potentially as an auxiliary head or separate model
   trained with a loss designed for extreme class imbalance (e.g. focal loss), rather than relying
   on a regression model's raw output crossing a threshold post-hoc.

## Screenshots

### Dashboard — Normal Network
![HydroGraph dashboard showing a normal network with no overflow](screenshots/dashboard-normal.png)

### Dashboard — Overflow Detected
![HydroGraph dashboard showing naive vs. GNN overflow comparison](screenshots/dashboard-overflow.png)
