"""
HydroGraph - Graph Convolutional Network for flow_rate prediction.

Architecture: 3 input node features -> GCNConv+ReLU hidden layers ->
single output value per node (predicted flow_rate).

Known limitation: GCNConv only uses node features (x); it does not
use edge_attr. Our pipes carry length/slope/roughness as edge
features, which are physically important to flow but are currently
ignored by this architecture. We're starting with plain GCN because
our dataset is tiny (10 nodes), and an edge-aware layer like NNConv
(which uses a small neural net to turn edge_attr into per-edge
transform weights) has more parameters than this dataset can support.
Revisit NNConv/a custom MessagePassing layer once the dataset grows.
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv


class FlowGCN(torch.nn.Module):
    def __init__(self, in_channels: int = 3, hidden_channels: int = 16):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor = None) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = self.conv3(x, edge_index)
        return x.squeeze(-1)  # [num_nodes, 1] -> [num_nodes]


class FlowGNN_EdgeAware(torch.nn.Module):
    """
    EXPERIMENTAL - documented comparison, NOT the deployed model.
    The deployed model is FlowGCN, trained by model/train.py and
    saved to model/flow_gcn.pt.

    Edge-aware GNN using GATv2Conv with edge_dim, so pipe features
    (length, slope, roughness) directly influence each node's
    attention-weighted aggregation of its neighbors - unlike FlowGCN,
    which only ever looks at node features.

    GATv2Conv chosen over NNConv/TransformerConv as the smallest step
    up in parameter count that's still edge-aware: NNConv generates a
    full per-edge weight matrix via an MLP (256 params/edge at
    hidden_channels=16), which is too much capacity for ~70 training
    graphs; TransformerConv adds separate query/key/value projections
    on top of that. GATv2Conv folds edge_attr into the attention score
    with a much smaller parameter increase over plain GCN.

    Result (see model/RESULTS.md, v3/v5/v6): despite tuning learning
    rate and adding a ReduceLROnPlateau scheduler, this architecture
    consistently underperformed plain FlowGCN on this dataset size
    (800 graphs) on overall test R^2, with only a small edge on
    overflow-node R^2. Kept in the codebase as a documented, ran
    comparison - not deployed. Run
    model/train_edge_aware_experiment.py to reproduce.
    """

    def __init__(self, in_channels: int = 3, hidden_channels: int = 16, edge_dim: int = 3, heads: int = 2):
        super().__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_channels, edge_dim=edge_dim, heads=heads, concat=True)
        self.conv2 = GATv2Conv(hidden_channels * heads, hidden_channels, edge_dim=edge_dim, heads=heads, concat=True)
        self.conv3 = GATv2Conv(hidden_channels * heads, 1, edge_dim=edge_dim, heads=1, concat=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = self.conv3(x, edge_index, edge_attr)
        return x.squeeze(-1)  # [num_nodes, 1] -> [num_nodes]


if __name__ == "__main__":
    # Quick manual test: load the sample network, run one untrained
    # forward pass through both architectures, and check output shapes
    # are sane. This only verifies wiring, not accuracy.
    from data_loader import load_graph

    data = load_graph("data_generation/sample_network.json")

    print("=== FlowGCN (baseline, node-features only) ===")
    gcn = FlowGCN(in_channels=data.x.shape[1], hidden_channels=16)
    gcn_out = gcn(data.x, data.edge_index)
    print(f"Output shape: {tuple(gcn_out.shape)}")
    print(f"Predicted (untrained): {gcn_out}")

    print("\n=== FlowGNN_EdgeAware (uses edge_attr) ===")
    edge_model = FlowGNN_EdgeAware(in_channels=data.x.shape[1], hidden_channels=16, edge_dim=data.edge_attr.shape[1])
    edge_out = edge_model(data.x, data.edge_index, data.edge_attr)
    print(f"Output shape: {tuple(edge_out.shape)}")
    print(f"Predicted (untrained): {edge_out}")

    print(f"\nActual flow_rate: {data.y}")
