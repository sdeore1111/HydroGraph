"""
HydroGraph - Training script for the DEPLOYED model: FlowGCN (v4).

FlowGCN was selected as the final model over the edge-aware
alternative (FlowGNN_EdgeAware) after direct comparison - see
model/RESULTS.md for the full v1-v6 experiment history and
model/train_edge_aware_experiment.py for the edge-aware run that
justified sticking with plain GCN. Summary: FlowGCN outperformed
FlowGNN_EdgeAware on this dataset size (800 graphs) on every metric
except a small overflow-node edge, and is the simpler, more
defensible choice to deploy.

Running this script trains FlowGCN on the 800-graph mixed
normal/stressed dataset with a graph-level 70/15/15 train/val/test
split, early stopping on validation loss, and saves the best weights
to model/flow_gcn.pt - the file the backend loads for inference.
"""

import copy

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from data_loader import load_dataset, load_split_dataset, split_dataset
from gnn_model import FlowGCN

DATASET_PATH = "data_generation/dataset.json"
MODEL_SAVE_PATH = "model/flow_gcn.pt"
BATCH_SIZE = 8
MAX_EPOCHS = 300
EARLY_STOP_PATIENCE = 15
LEARNING_RATE = 0.01
HIDDEN_CHANNELS = 16
PRINT_EVERY = 5
SEED = 42


def run_epoch(model, loader, optimizer=None) -> float:
    """
    Run one pass over a DataLoader. If optimizer is given, trains
    (backprop + step); otherwise just evaluates. Returns the average
    per-graph MSE loss for the epoch.
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_graphs = 0

    for batch in loader:
        if is_train:
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index)
            loss = F.mse_loss(out, batch.y)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                out = model(batch.x, batch.edge_index)
                loss = F.mse_loss(out, batch.y)

        # Weight by number of graphs in the batch so the final average
        # is a per-graph average, not skewed by uneven batch sizes.
        total_loss += loss.item() * batch.num_graphs
        total_graphs += batch.num_graphs

    return total_loss / total_graphs


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """MSE, MAE, and R^2 over a flat set of node predictions/targets."""
    mse = F.mse_loss(pred, target).item()
    mae = F.l1_loss(pred, target).item()

    ss_res = torch.sum((target - pred) ** 2)
    ss_tot = torch.sum((target - target.mean()) ** 2)
    r2 = (1 - ss_res / ss_tot).item() if ss_tot > 0 else float("nan")

    return {"mse": mse, "mae": mae, "r2": r2}


def evaluate_test_set(model, test_list):
    """
    Run the model over every test graph individually (not batched) so
    we can also split predictions into "overflow nodes" vs "normal
    nodes" and compare accuracy on each - the overflow nodes are the
    harder, higher-stakes case the proposal cares about.
    """
    model.eval()

    all_pred, all_target = [], []
    overflow_pred, overflow_target = [], []
    normal_pred, normal_target = [], []

    with torch.no_grad():
        for data in test_list:
            out = model(data.x, data.edge_index)

            all_pred.append(out)
            all_target.append(data.y)

            overflow_mask = data.overflow_mask
            if overflow_mask.any():
                overflow_pred.append(out[overflow_mask])
                overflow_target.append(data.y[overflow_mask])
            if (~overflow_mask).any():
                normal_pred.append(out[~overflow_mask])
                normal_target.append(data.y[~overflow_mask])

    overall = compute_metrics(torch.cat(all_pred), torch.cat(all_target))

    overflow_metrics = (
        compute_metrics(torch.cat(overflow_pred), torch.cat(overflow_target))
        if overflow_pred
        else None
    )
    normal_metrics = (
        compute_metrics(torch.cat(normal_pred), torch.cat(normal_target))
        if normal_pred
        else None
    )

    return overall, overflow_metrics, normal_metrics


def print_metrics_block(title: str, overall: dict, overflow_metrics: dict, normal_metrics: dict):
    print(f"\n=== {title} ===")
    print(f"  Overall  -> MSE: {overall['mse']:.4f}, MAE: {overall['mae']:.4f}, R2: {overall['r2']:.4f}")
    if overflow_metrics:
        print(f"  Overflow -> MSE: {overflow_metrics['mse']:.4f}, MAE: {overflow_metrics['mae']:.4f}, R2: {overflow_metrics['r2']:.4f}")
    else:
        print("  Overflow -> no overflow nodes in test set this split")
    if normal_metrics:
        print(f"  Normal   -> MSE: {normal_metrics['mse']:.4f}, MAE: {normal_metrics['mae']:.4f}, R2: {normal_metrics['r2']:.4f}")


def attach_overflow_masks(train_list, val_list, test_list, dataset_path, seed):
    """
    Reload the raw dataset and recompute the same graph-level split
    used by load_split_dataset(), purely to recover each node's
    overflow flag (not part of the standardized Data object) and
    attach it as a boolean mask on each Data object.
    """
    dataset = load_dataset(dataset_path)
    train_graphs, val_graphs, test_graphs = split_dataset(dataset, seed=seed)

    for data_list, graphs in [
        (train_list, train_graphs),
        (val_list, val_graphs),
        (test_list, test_graphs),
    ]:
        for data, graph_json in zip(data_list, graphs):
            overflow_flags = [n["overflow"] > 0 for n in graph_json["nodes"]]
            data.overflow_mask = torch.tensor(overflow_flags, dtype=torch.bool)


def train():
    torch.manual_seed(SEED)

    train_list, val_list, test_list = load_split_dataset(DATASET_PATH, seed=SEED)
    attach_overflow_masks(train_list, val_list, test_list, DATASET_PATH, SEED)

    print(f"Train graphs: {len(train_list)}, Val graphs: {len(val_list)}, Test graphs: {len(test_list)}")

    train_loader = DataLoader(train_list, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_list, batch_size=BATCH_SIZE, shuffle=False)

    model = FlowGCN(in_channels=train_list[0].x.shape[1], hidden_channels=HIDDEN_CHANNELS)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    epochs_run = 0

    print(f"\n--- Training FlowGCN (v4, deployed model) ---")
    for epoch in range(1, MAX_EPOCHS + 1):
        epochs_run = epoch
        train_loss = run_epoch(model, train_loader, optimizer)
        val_loss = run_epoch(model, val_loader, optimizer=None)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch % PRINT_EVERY == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | Train MSE: {train_loss:8.4f} | Val MSE: {val_loss:8.4f}")

        if epochs_without_improvement >= EARLY_STOP_PATIENCE:
            print(f"Early stopping at epoch {epoch} (no val improvement for {EARLY_STOP_PATIENCE} epochs).")
            break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\nSaved best FlowGCN weights (val MSE={best_val_loss:.4f}, {epochs_run} epochs run) to {MODEL_SAVE_PATH}")

    overall, overflow_metrics, normal_metrics = evaluate_test_set(model, test_list)
    print_metrics_block(
        f"v4 FINAL (DEPLOYED) - FlowGCN, {len(train_list)}-graph training set, TEST set results",
        overall, overflow_metrics, normal_metrics,
    )


if __name__ == "__main__":
    train()
