"""
EXPERIMENTAL - documented comparison, NOT the deployed model.

This script trains FlowGNN_EdgeAware (GATv2Conv, uses pipe
length/slope/roughness) and an in-script FlowGCN baseline side by
side, for the sole purpose of recording why the edge-aware
architecture was NOT selected as the final model. The deployed model
is FlowGCN, trained by model/train.py and saved to model/flow_gcn.pt.

Do not run this script expecting it to update model/flow_gcn.pt - it
doesn't save anything. See model/RESULTS.md for the full v1-v6
history and rationale.

Conclusion from this experiment (v3/v5/v6): across dataset sizes
(100 and 800 graphs) and two learning-rate/scheduler configurations,
FlowGNN_EdgeAware consistently underperformed plain FlowGCN on
overall test R^2, and only marginally beat it on overflow-node R^2.
Lowering the learning rate and adding ReduceLROnPlateau (v6) recovered
some performance over the original LR (v5), but training still
plateaued at almost the same epoch count either way - indicating the
bottleneck is GATv2Conv's extra parameters needing more than 800
graphs to pay off, not a tunable optimization artifact. Revisit this
architecture if the dataset grows substantially (thousands of graphs).
"""

import copy

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from data_loader import load_split_dataset
from gnn_model import FlowGCN, FlowGNN_EdgeAware
from train import attach_overflow_masks, compute_metrics, print_metrics_block

DATASET_PATH = "data_generation/dataset.json"
BATCH_SIZE = 8
MAX_EPOCHS = 300
EARLY_STOP_PATIENCE = 15
HIDDEN_CHANNELS = 16
PRINT_EVERY = 5
SEED = 42
OVERFLOW_LOSS_WEIGHT = 4.0


def weighted_mse_loss(pred, target, overflow_mask, overflow_weight):
    weights = torch.where(overflow_mask, overflow_weight, 1.0)
    squared_errors = (pred - target) ** 2
    return (squared_errors * weights).sum() / weights.sum()


def run_epoch(model, loader, uses_edge_attr, overflow_weight, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, total_graphs = 0.0, 0
    for batch in loader:
        edge_attr = batch.edge_attr if uses_edge_attr else None
        if is_train:
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, edge_attr)
            loss = weighted_mse_loss(out, batch.y, batch.overflow_mask, overflow_weight)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                out = model(batch.x, batch.edge_index, edge_attr)
                loss = weighted_mse_loss(out, batch.y, batch.overflow_mask, overflow_weight)

        total_loss += loss.item() * batch.num_graphs
        total_graphs += batch.num_graphs

    return total_loss / total_graphs


def evaluate_test_set(model, test_list, uses_edge_attr):
    model.eval()
    all_pred, all_target = [], []
    overflow_pred, overflow_target = [], []
    normal_pred, normal_target = [], []

    with torch.no_grad():
        for data in test_list:
            edge_attr = data.edge_attr if uses_edge_attr else None
            out = model(data.x, data.edge_index, edge_attr)
            all_pred.append(out)
            all_target.append(data.y)
            mask = data.overflow_mask
            if mask.any():
                overflow_pred.append(out[mask])
                overflow_target.append(data.y[mask])
            if (~mask).any():
                normal_pred.append(out[~mask])
                normal_target.append(data.y[~mask])

    overall = compute_metrics(torch.cat(all_pred), torch.cat(all_target))
    overflow = compute_metrics(torch.cat(overflow_pred), torch.cat(overflow_target)) if overflow_pred else None
    normal = compute_metrics(torch.cat(normal_pred), torch.cat(normal_target)) if normal_pred else None
    return overall, overflow, normal


def train_one_model(model, train_list, val_list, uses_edge_attr, overflow_weight, label, lr, use_scheduler):
    train_loader = DataLoader(train_list, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_list, batch_size=BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
        if use_scheduler else None
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    epochs_run = 0

    print(f"\n--- Training {label} (lr={lr}, scheduler={'ReduceLROnPlateau' if use_scheduler else 'none'}) ---")
    for epoch in range(1, MAX_EPOCHS + 1):
        epochs_run = epoch
        train_loss = run_epoch(model, train_loader, uses_edge_attr, overflow_weight, optimizer)
        val_loss = run_epoch(model, val_loader, uses_edge_attr, overflow_weight, optimizer=None)
        if scheduler is not None:
            scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch % PRINT_EVERY == 0 or epoch == 1:
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch:4d} | Train loss: {train_loss:8.4f} | Val loss: {val_loss:8.4f} | LR: {current_lr:.5f}")

        if epochs_without_improvement >= EARLY_STOP_PATIENCE:
            print(f"Early stopping at epoch {epoch} (no val improvement for {EARLY_STOP_PATIENCE} epochs).")
            break

    model.load_state_dict(best_state)
    return model, best_val_loss, epochs_run


def run_experiment():
    torch.manual_seed(SEED)
    train_list, val_list, test_list = load_split_dataset(DATASET_PATH, seed=SEED)
    attach_overflow_masks(train_list, val_list, test_list, DATASET_PATH, SEED)

    in_channels = train_list[0].x.shape[1]
    edge_dim = train_list[0].edge_attr.shape[1]

    gcn = FlowGCN(in_channels=in_channels, hidden_channels=HIDDEN_CHANNELS)
    gcn, _, gcn_epochs = train_one_model(
        gcn, train_list, val_list, uses_edge_attr=False, overflow_weight=1.0,
        label="baseline FlowGCN (for comparison only)", lr=0.01, use_scheduler=False,
    )
    gcn_overall, gcn_overflow, gcn_normal = evaluate_test_set(gcn, test_list, uses_edge_attr=False)

    edge_model = FlowGNN_EdgeAware(in_channels=in_channels, hidden_channels=HIDDEN_CHANNELS, edge_dim=edge_dim)
    edge_model, _, edge_epochs = train_one_model(
        edge_model, train_list, val_list, uses_edge_attr=True, overflow_weight=OVERFLOW_LOSS_WEIGHT,
        label="FlowGNN_EdgeAware (v6 tuned LR + scheduler)", lr=0.005, use_scheduler=True,
    )
    edge_overall, edge_overflow, edge_normal = evaluate_test_set(edge_model, test_list, uses_edge_attr=True)

    print_metrics_block(f"baseline FlowGCN ({gcn_epochs} epochs) - not saved, comparison only", gcn_overall, gcn_overflow, gcn_normal)
    print_metrics_block(f"FlowGNN_EdgeAware ({edge_epochs} epochs) - not saved, experimental", edge_overall, edge_overflow, edge_normal)
    print("\nNOTE: this script does not save any weights. The deployed model is trained by model/train.py.")


if __name__ == "__main__":
    run_experiment()
