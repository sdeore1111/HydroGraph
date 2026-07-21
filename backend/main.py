"""
HydroGraph backend - FastAPI app.

Endpoints:
  GET  /health            - liveness check.
  POST /network/generate  - generates a new random network using the
                             existing data_generation pipeline
                             (generate_manholes -> generate_pipes ->
                             simulate_flow); returns nodes+edges JSON.
  POST /network/predict   - takes a network JSON, runs it through the
                             deployed FlowGCN model, returns predicted
                             flow_rate per node.
  POST /network/compare   - takes a network JSON, computes BOTH a
                             naive proportional flow split and the GNN
                             prediction, and returns them side by side
                             per node plus each approach's overflow set.

The trained model (model/flow_gcn.pt) and its training-time feature
normalization stats are loaded ONCE at startup (see `lifespan` below),
not per-request - re-loading weights or refitting normalization on
every call would be wasteful and, worse, per-request normalization
would use each request's own stats instead of the stats the model was
actually trained on (see model/data_loader.py's
build_single_graph_data() docstring for why that would bias
predictions).
"""

import os
import sys
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "data_generation"), os.path.join(PROJECT_ROOT, "model")):
    if path not in sys.path:
        sys.path.insert(0, path)

from generate_network import generate_manholes, generate_pipes, graph_to_dict, rng, simulate_flow  # noqa: E402
from generate_dataset import MODE_SETTINGS  # noqa: E402
from data_loader import build_single_graph_data, load_training_stats  # noqa: E402
from gnn_model import FlowGCN  # noqa: E402

from flow_baseline import naive_proportional_flow  # noqa: E402
from schemas import (  # noqa: E402
    CompareResponse,
    EdgeIO,
    GenerateRequest,
    HealthResponse,
    NodeComparison,
    NodeIO,
    NodePrediction,
    NetworkIO,
    PredictResponse,
)

MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "flow_gcn.pt")
DATASET_PATH = os.path.join(PROJECT_ROOT, "data_generation", "dataset.json")
HIDDEN_CHANNELS = 16

# Populated once at startup by `lifespan`, read (never mutated) per-request.
state: dict = {"model": None, "x_stats": None, "edge_stats": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = FlowGCN(in_channels=3, hidden_channels=HIDDEN_CHANNELS)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()

    x_stats, edge_stats = load_training_stats(DATASET_PATH)

    state["model"] = model
    state["x_stats"] = x_stats
    state["edge_stats"] = edge_stats

    yield

    state.clear()


app = FastAPI(title="HydroGraph API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _network_to_dict(network: NetworkIO) -> dict:
    """Pydantic model -> plain dict shape expected by data_loader.py."""
    return {
        "nodes": [n.model_dump() for n in network.nodes],
        "edges": [e.model_dump() for e in network.edges],
    }


def _run_gnn(network: NetworkIO) -> dict[int, float]:
    """Run the loaded FlowGCN over a network, return {node_id: predicted_flow_rate}."""
    graph_dict = _network_to_dict(network)
    data = build_single_graph_data(graph_dict, state["x_stats"], state["edge_stats"])

    with torch.no_grad():
        predictions = state["model"](data.x, data.edge_index)

    node_ids = [n.id for n in network.nodes]
    return {node_id: float(pred) for node_id, pred in zip(node_ids, predictions)}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=state["model"] is not None)


@app.post("/network/generate", response_model=NetworkIO)
def generate_network_endpoint(request: GenerateRequest) -> NetworkIO:
    if request.mode not in MODE_SETTINGS:
        raise HTTPException(status_code=400, detail=f"Unknown mode '{request.mode}', expected one of {list(MODE_SETTINGS)}")
    settings = MODE_SETTINGS[request.mode]

    if request.num_nodes is not None:
        num_nodes = request.num_nodes
    else:
        num_nodes = int(rng.integers(request.min_nodes, request.max_nodes + 1))

    G = generate_manholes(num_nodes=num_nodes, capacity_range=settings["capacity_range"])
    G = generate_pipes(G)
    G = simulate_flow(G, base_inflow_range=settings["base_inflow_range"])

    graph_dict = graph_to_dict(G)
    return NetworkIO(
        nodes=[NodeIO(**n) for n in graph_dict["nodes"]],
        edges=[EdgeIO(**e) for e in graph_dict["edges"]],
    )


@app.post("/network/predict", response_model=PredictResponse)
def predict_endpoint(network: NetworkIO) -> PredictResponse:
    gnn_flow = _run_gnn(network)

    predictions = [
        NodePrediction(
            id=n.id,
            predicted_flow_rate=gnn_flow[n.id],
            capacity=n.capacity,
            predicted_overflow=gnn_flow[n.id] > n.capacity,
        )
        for n in network.nodes
    ]
    return PredictResponse(predictions=predictions)


@app.post("/network/compare", response_model=CompareResponse)
def compare_endpoint(network: NetworkIO) -> CompareResponse:
    naive_flow = naive_proportional_flow(network)
    gnn_flow = _run_gnn(network)

    comparisons = []
    naive_overflow_count = 0
    gnn_overflow_count = 0

    for n in network.nodes:
        naive_overflow = naive_flow[n.id] > n.capacity
        gnn_overflow = gnn_flow[n.id] > n.capacity
        naive_overflow_count += int(naive_overflow)
        gnn_overflow_count += int(gnn_overflow)

        comparisons.append(
            NodeComparison(
                id=n.id,
                capacity=n.capacity,
                naive_flow_rate=naive_flow[n.id],
                naive_overflow=naive_overflow,
                gnn_flow_rate=gnn_flow[n.id],
                gnn_overflow=gnn_overflow,
            )
        )

    return CompareResponse(
        nodes=comparisons,
        naive_overflow_count=naive_overflow_count,
        gnn_overflow_count=gnn_overflow_count,
    )
