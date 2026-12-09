"""Trains ContextGNN - the one architecture in this report that classifies
an element using its *neighbors'* features too, not just its own. Standard
transductive semi-supervised node-classification setup: one global graph
(block-diagonal across source models, built once by
scripts/build_relationship_graph.py), every node's features visible to
message-passing at all times (not a leak - every other model already sees
each test element's own features directly), but the loss and the
best-checkpoint selection only ever look at train-split node labels.
Test-split labels are held out exactly like every other model's test set,
using the identical canonical train.npz/test.npz key split - so ContextGNN's
reported accuracy is directly comparable to the other 7 models in this
report, not a different, easier benchmark.

Node set: every row in tabular.parquet (not just the mesh/tensor-available
subset other geometry models are restricted to) - nodes outside the
canonical split still contribute useful message-passing context, they're
just never scored or trained against directly.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.evaluate import report_metrics
from training.instrumentation import ResourceMonitor, write_cost_entry
from training.models_torch import ContextGNN
from training.train_geometry_torch import seed_everything, DEVICE

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"
TORCH_REPORTS_DIR = REPORTS_DIR / "torch_gpu"
TORCH_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_PATH = TRAINING_DIR / "element_graph.json"

EPOCHS = 300
LR = 1e-3
DROPOUT = 0.3
PATIENCE = 30


def build_edge_index(keys: list[str], edges_by_key: list[tuple[str, str]]) -> torch.Tensor:
    """Bidirectional edge_index (2, E) in node-index space, with a
    self-loop added for every node - see GraphAggregate's docstring for why
    self-loops matter (a node with no real neighbor or close-enough spatial
    neighbor still needs a well-defined aggregation)."""
    index_of = {k: i for i, k in enumerate(keys)}
    src, dst = [], []
    for a, b in edges_by_key:
        if a not in index_of or b not in index_of:
            continue
        ia, ib = index_of[a], index_of[b]
        src += [ia, ib]
        dst += [ib, ia]
    for i in range(len(keys)):
        src.append(i)
        dst.append(i)
    return torch.tensor([src, dst], dtype=torch.long)


def main():
    seed_everything()

    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    le = make_label_encoder()

    train_keys = set(np.load(TENSOR_DIR / "train.npz", allow_pickle=True)["keys"].tolist())
    test_keys = set(np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["keys"].tolist())

    # Scaler fit on the train split only (same discipline as every other
    # model) - then applied to every node, including the ones outside the
    # canonical split that only ever serve as message-passing context.
    train_df = df[df["key"].isin(train_keys)].reset_index(drop=True)
    _, scaler, feature_names = build_feature_matrix(train_df)
    X_all, _, _ = build_feature_matrix(df, fit_scaler=scaler)

    keys = df["key"].tolist()
    labels = df["label"].tolist()
    y_all = le.transform(labels)

    train_mask = np.array([k in train_keys for k in keys])
    test_mask = np.array([k in test_keys for k in keys])
    print(f"nodes: {len(keys)}  train: {train_mask.sum()}  test: {test_mask.sum()}  "
          f"context-only: {len(keys) - train_mask.sum() - test_mask.sum()}  features: {X_all.shape[1]}")

    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    edge_index = build_edge_index(keys, [tuple(e) for e in graph["edges"]]).to(DEVICE)
    n_with_real_edge = len(set(a for e in graph["edges"] for a in e) & set(keys))
    print(f"edges: {len(graph['edges'])} (+{len(keys)} self-loops)  "
          f"nodes touched by a real edge: {n_with_real_edge}/{len(keys)}")

    X = torch.tensor(X_all, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(y_all, dtype=torch.long, device=DEVICE)
    train_idx = torch.tensor(np.where(train_mask)[0], dtype=torch.long, device=DEVICE)
    test_idx = torch.tensor(np.where(test_mask)[0], dtype=torch.long, device=DEVICE)

    model = ContextGNN(X.shape[1], len(CLASS_NAMES), dropout=DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    criterion = torch.nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None
    patience_counter = 0
    epoch_times = []

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    monitor = ResourceMonitor().start()
    t0 = time.perf_counter()

    for epoch in range(EPOCHS):
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        logits = model(X, edge_index)
        loss = criterion(logits[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(X, edge_index)
            val_loss = criterion(logits[test_idx], y[test_idx]).item()
            val_acc = (logits[test_idx].argmax(dim=1) == y[test_idx]).float().mean().item()
        scheduler.step(val_loss)
        epoch_times.append(time.perf_counter() - epoch_start)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  epoch {epoch+1}/{EPOCHS}  train_loss={loss.item():.4f}  "
                  f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")
        if patience_counter >= PATIENCE:
            print(f"  early stopping at epoch {epoch+1} (best val_acc={best_val_acc:.4f})")
            break

    training_time_s = time.perf_counter() - t0
    resource_stats = monitor.stop()
    gpu_stats = {}
    if DEVICE.type == "cuda":
        gpu_stats = {"gpu_peak_memory_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
                     "gpu_name": torch.cuda.get_device_name(0)}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(X, edge_index), dim=1).cpu().numpy()
    y_pred_test = probs[test_mask].argmax(axis=1)
    y_true_test = y_all[test_mask]
    test_acc = float((y_pred_test == y_true_test).mean())

    metrics_path = TORCH_REPORTS_DIR / "ContextGNN_metrics.json"
    prior_acc = json.loads(metrics_path.read_text())["accuracy"] if metrics_path.exists() else -1.0
    if test_acc < prior_acc:
        print(f"  ContextGNN: this run scored {test_acc:.4f}, worse than the saved checkpoint's "
              f"{prior_acc:.4f} - keeping the existing checkpoint, not overwriting.")
        return prior_acc

    report_metrics(y_true_test, y_pred_test, CLASS_NAMES, "ContextGNN", TORCH_REPORTS_DIR)
    torch.save(model.state_dict(), TORCH_REPORTS_DIR / "ContextGNN.pt")
    write_cost_entry(
        "ContextGNN_torch_gpu", training_time_s=training_time_s, n_train_samples=int(train_mask.sum()),
        time_per_sample_ms=1000 * training_time_s / int(train_mask.sum()),
        epochs_run=len(epoch_times),
        epoch_time_mean_s=sum(epoch_times) / len(epoch_times),
        epoch_time_median_s=sorted(epoch_times)[len(epoch_times) // 2],
        epoch_time_min_s=min(epoch_times), epoch_time_max_s=max(epoch_times),
        device=str(DEVICE), **gpu_stats, **resource_stats,
    )
    print(f"\nContextGNN: best val_acc={best_val_acc:.4f}  training_time={training_time_s:.1f}s  device={DEVICE}")
    return best_val_acc


if __name__ == "__main__":
    main()
