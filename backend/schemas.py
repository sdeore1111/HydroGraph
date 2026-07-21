"""
HydroGraph backend - Pydantic request/response schemas.
"""

from typing import Optional

from pydantic import BaseModel, Field


class NodeIO(BaseModel):
    """One manhole, as produced by data_generation.generate_network / consumed by inference."""
    id: int
    x: float
    y: float
    elevation: float
    depth: float
    capacity: float
    base_inflow: Optional[float] = None
    flow_rate: Optional[float] = None
    overflow: Optional[float] = None


class EdgeIO(BaseModel):
    """One pipe, as produced by data_generation.generate_network / consumed by inference."""
    source: int
    target: int
    length: float
    slope: float
    roughness: float
    flow_rate: Optional[float] = None
    pressure_loss: Optional[float] = None


class NetworkIO(BaseModel):
    """Full network payload shape shared by generate/predict/compare."""
    nodes: list[NodeIO]
    edges: list[EdgeIO]


class GenerateRequest(BaseModel):
    num_nodes: Optional[int] = Field(default=None, description="Fixed node count. If omitted, a random value in [min_nodes, max_nodes] is used.")
    min_nodes: int = 8
    max_nodes: int = 20
    mode: str = Field(default="normal", description="'normal' or 'stressed' capacity/inflow regime, see data_generation.generate_dataset.MODE_SETTINGS")


class NodePrediction(BaseModel):
    id: int
    predicted_flow_rate: float
    capacity: float
    predicted_overflow: bool


class PredictResponse(BaseModel):
    predictions: list[NodePrediction]


class NodeComparison(BaseModel):
    id: int
    capacity: float
    naive_flow_rate: float
    naive_overflow: bool
    gnn_flow_rate: float
    gnn_overflow: bool


class CompareResponse(BaseModel):
    nodes: list[NodeComparison]
    naive_overflow_count: int
    gnn_overflow_count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
