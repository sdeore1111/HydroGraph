"""
HydroGraph - JSON to PyTorch Geometric Data loader.

Converts network JSON (single graph or a multi-graph dataset)
produced by data_generation/ into torch_geometric.data.Data objects
suitable for GNN training.
"""

import json

import torch
from torch_geometric.data import Data

NODE_FEATURE_KEYS = ["elevation", "depth", "capacity"]
EDGE_FEATURE_KEYS = ["length", "slope", "roughness"]
TARGET_KEY = "flow_rate"


def _standardize(tensor: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Apply z-score standardization using precomputed mean/std."""
    return (tensor - mean) / std


def _mean_std(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-column mean/std for z-score standardization.

    Z-score is used instead of min-max scaling because our features
    are physical measurements with no fixed upper bound, and z-score
    is less distorted by a single unusually large/small node or pipe
    than min-max would be.
    """
    mean = tensor.mean(dim=0, keepdim=True)
    std = tensor.std(dim=0, keepdim=True)
    std[std == 0] = 1.0  # avoid divide-by-zero for a constant column
    return mean, std


def _graph_dict_to_raw_tensors(graph_json: dict):
    """Extract raw (unnormalized) x, edge_index, edge_attr, y tensors from one graph dict."""
    nodes = graph_json["nodes"]
    edges = graph_json["edges"]

    node_ids = [n["id"] for n in nodes]
    id_to_index = {node_id: i for i, node_id in enumerate(node_ids)}

    x_raw = torch.tensor(
        [[n[key] for key in NODE_FEATURE_KEYS] for n in nodes],
        dtype=torch.float,
    )
    y = torch.tensor([n[TARGET_KEY] for n in nodes], dtype=torch.float)

    # Build both directions per pipe so message passing can flow both
    # ways during training, even though physical flow is downhill-only.
    sources, targets, edge_feats = [], [], []
    for e in edges:
        u, v = id_to_index[e["source"]], id_to_index[e["target"]]
        feats = [e[key] for key in EDGE_FEATURE_KEYS]
        sources += [u, v]
        targets += [v, u]
        edge_feats += [feats, feats]

    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    edge_attr_raw = torch.tensor(edge_feats, dtype=torch.float)

    return x_raw, edge_index, edge_attr_raw, y


def load_graph(filepath: str) -> Data:
    """
    Load a SINGLE network JSON file (as produced by export_to_json)
    and build one PyTorch Geometric Data object, normalized using its
    own statistics. Kept for the single-graph workflow / quick tests.
    """
    with open(filepath, "r") as f:
        graph_json = json.load(f)

    x_raw, edge_index, edge_attr_raw, y = _graph_dict_to_raw_tensors(graph_json)
    x_mean, x_std = _mean_std(x_raw)
    e_mean, e_std = _mean_std(edge_attr_raw)

    x = _standardize(x_raw, x_mean, x_std)
    edge_attr = _standardize(edge_attr_raw, e_mean, e_std)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)


def load_dataset(filepath: str) -> list:
    """Load the raw JSON list of graph dicts from generate_dataset.py's output."""
    with open(filepath, "r") as f:
        return json.load(f)


def split_dataset(
    dataset: list,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple:
    """
    Split a list of graph dicts at the GRAPH level into train/val/test
    subsets (not node level - see model/train.py for why this matters).

    Returns:
        (train_graphs, val_graphs, test_graphs) - each a list of dicts.
    """
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(dataset), generator=generator).tolist()

    num_train = int(len(dataset) * train_frac)
    num_val = int(len(dataset) * val_frac)

    train_idx = perm[:num_train]
    val_idx = perm[num_train:num_train + num_val]
    test_idx = perm[num_train + num_val:]

    train_graphs = [dataset[i] for i in train_idx]
    val_graphs = [dataset[i] for i in val_idx]
    test_graphs = [dataset[i] for i in test_idx]

    return train_graphs, val_graphs, test_graphs


def build_single_graph_data(graph_json: dict, x_stats: tuple, edge_stats: tuple) -> Data:
    """
    Convert ONE graph dict into a PyG Data object using externally
    provided (mean, std) stats - the same normalization used at
    inference time by the backend, so a live-generated network is
    scaled identically to how the deployed model was trained (see
    load_training_stats() below). Using a graph's own stats instead
    (like load_graph() does) would systematically bias predictions.
    """
    x_mean, x_std = x_stats
    e_mean, e_std = edge_stats

    x_raw, edge_index, edge_attr_raw, y = _graph_dict_to_raw_tensors(graph_json)
    x = _standardize(x_raw, x_mean, x_std)
    edge_attr = _standardize(edge_attr_raw, e_mean, e_std)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)


def load_training_stats(filepath: str, train_frac: float = 0.7, val_frac: float = 0.15, seed: int = 42) -> tuple:
    """
    Recompute the (x_stats, edge_stats) normalization used to train
    the deployed model, from the same training split (same seed).
    Intended to be called once at backend startup, not per-request.
    """
    dataset = load_dataset(filepath)
    train_graphs, _, _ = split_dataset(dataset, train_frac, val_frac, seed)

    all_x_raw, all_edge_raw = [], []
    for g in train_graphs:
        x_raw, _, edge_attr_raw, _ = _graph_dict_to_raw_tensors(g)
        all_x_raw.append(x_raw)
        all_edge_raw.append(edge_attr_raw)

    x_stats = _mean_std(torch.cat(all_x_raw, dim=0))
    edge_stats = _mean_std(torch.cat(all_edge_raw, dim=0))
    return x_stats, edge_stats


def build_data_list(graphs: list, x_stats: tuple, edge_stats: tuple) -> list:
    """
    Convert a list of graph dicts into a list of PyG Data objects,
    normalized using externally-provided (mean, std) stats - so val/test
    graphs are scaled with train-set statistics, never their own.
    """
    x_mean, x_std = x_stats
    e_mean, e_std = edge_stats

    data_list = []
    for graph_json in graphs:
        x_raw, edge_index, edge_attr_raw, y = _graph_dict_to_raw_tensors(graph_json)
        x = _standardize(x_raw, x_mean, x_std)
        edge_attr = _standardize(edge_attr_raw, e_mean, e_std)
        data_list.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y))

    return data_list


def load_split_dataset(filepath: str, train_frac: float = 0.7, val_frac: float = 0.15, seed: int = 42):
    """
    Load a multi-graph dataset JSON, split it at the graph level into
    train/val/test, and return normalized PyG Data lists for each -
    ready to hand to torch_geometric.loader.DataLoader.

    Normalization stats (mean/std) are computed ONLY from the training
    graphs, then applied to train/val/test alike, so no information
    about val/test graphs leaks into how features are scaled.

    Returns:
        (train_list, val_list, test_list) - each a list of Data objects.
    """
    dataset = load_dataset(filepath)
    train_graphs, val_graphs, test_graphs = split_dataset(dataset, train_frac, val_frac, seed)

    # Fit normalization stats on TRAIN graphs only (shared helper also
    # used by the backend at startup - see load_training_stats()).
    x_stats, edge_stats = load_training_stats(filepath, train_frac, val_frac, seed)

    train_list = build_data_list(train_graphs, x_stats, edge_stats)
    val_list = build_data_list(val_graphs, x_stats, edge_stats)
    test_list = build_data_list(test_graphs, x_stats, edge_stats)

    return train_list, val_list, test_list


if __name__ == "__main__":
    # Quick manual test 1: single-graph loading still works.
    data = load_graph("data_generation/sample_network.json")
    print("=== Single graph (sample_network.json) ===")
    print(f"x.shape:          {tuple(data.x.shape)}")
    print(f"edge_index.shape: {tuple(data.edge_index.shape)}")
    print(f"edge_attr.shape:  {tuple(data.edge_attr.shape)}")
    print(f"y.shape:          {tuple(data.y.shape)}")

    # Quick manual test 2: multi-graph dataset loading + graph-level split.
    train_list, val_list, test_list = load_split_dataset("data_generation/dataset.json")
    print("\n=== Multi-graph dataset (dataset.json) ===")
    print(f"Train graphs: {len(train_list)}, Val graphs: {len(val_list)}, Test graphs: {len(test_list)}")
    print(f"First train graph: x.shape={tuple(train_list[0].x.shape)}, "
          f"edge_index.shape={tuple(train_list[0].edge_index.shape)}, "
          f"edge_attr.shape={tuple(train_list[0].edge_attr.shape)}, "
          f"y.shape={tuple(train_list[0].y.shape)}")
    print(f"First val graph:   x.shape={tuple(val_list[0].x.shape)}")
    print(f"First test graph:  x.shape={tuple(test_list[0].x.shape)}")
