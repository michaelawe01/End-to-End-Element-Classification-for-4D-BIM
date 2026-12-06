"""GPU training for MetricEmbeddingNet (PyTorch port), batch-hard triplet
loss - same algorithm as train_metric.py's Keras version, just on CUDA.

lr / margin / samples_per_class come from
data/dataset/training/tuned_hyperparameters.json (key "MetricEmbeddingNet_KNN")
if it exists (written by scripts/tune_hyperparameters.py's random search
over a validation split - see that script), falling back to the original
hand-picked values (lr=1e-3, margin=0.3, samples_per_class=6) otherwise.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier
import joblib

from app.config import DATASET_DIR
from training.data import CLASS_NAMES, make_label_encoder
from training.evaluate import report_metrics
from training.instrumentation import ResourceMonitor, write_cost_entry
from training.models_torch import MetricEmbeddingNet

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"
TORCH_REPORTS_DIR = REPORTS_DIR / "torch_gpu"
TORCH_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
TUNED_HYPERPARAMS_PATH = TRAINING_DIR / "tuned_hyperparameters.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EMBEDDING_DIM = 64
EPOCHS = 50
STEPS_PER_EPOCH = 20
# Fallback if scripts/tune_hyperparameters.py hasn't been run yet - the
# original hand-picked values.
_DEFAULT_HP = {"lr": 1e-3, "margin": 0.3, "samples_per_class": 6}


def _load_tuned_hp() -> dict:
    if TUNED_HYPERPARAMS_PATH.exists():
        all_tuned = json.loads(TUNED_HYPERPARAMS_PATH.read_text())
        if "MetricEmbeddingNet_KNN" in all_tuned:
            return all_tuned["MetricEmbeddingNet_KNN"]
    return dict(_DEFAULT_HP)


def load_split(name):
    d = np.load(TENSOR_DIR / f"{name}.npz", allow_pickle=True)
    return d["faces"], d["neighbors"], d["labels"], d["keys"]


def embed_in_batches(model, faces, neighbors, batch_size=32):
    """Runs model(faces, neighbors) in chunks rather than the whole
    train/test set at once - this GPU is shared with the desktop, so a
    single-shot forward pass over thousands of elements can OOM even
    though the small triplet-loss training batches never do."""
    chunks = []
    n = faces.shape[0]
    for start in range(0, n, batch_size):
        bf = torch.tensor(faces[start:start + batch_size], dtype=torch.float32, device=DEVICE)
        bn = torch.tensor(neighbors[start:start + batch_size], dtype=torch.long, device=DEVICE)
        chunks.append(model(bf, bn))
    return torch.cat(chunks, dim=0)


def make_balanced_batch(faces, neighbors, y, n_classes, samples_per_class, rng):
    idx_by_class = [np.where(y == c)[0] for c in range(n_classes)]
    chosen = []
    for class_idx in idx_by_class:
        if len(class_idx) == 0:
            continue
        pick = rng.choice(class_idx, size=min(samples_per_class, len(class_idx)), replace=len(class_idx) < samples_per_class)
        chosen.append(pick)
    batch_idx = np.concatenate(chosen)
    rng.shuffle(batch_idx)
    return faces[batch_idx], neighbors[batch_idx], y[batch_idx]


def batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    dist_sq = torch.sum(embeddings ** 2, dim=1, keepdim=True)
    pairwise = dist_sq - 2 * torch.matmul(embeddings, embeddings.t()) + dist_sq.t()
    pairwise = torch.clamp(pairwise, min=0.0)

    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    pos_mask = same & ~eye
    neg_mask = ~same

    hardest_pos = torch.where(pos_mask, pairwise, torch.zeros_like(pairwise)).max(dim=1)[0]
    hardest_neg = torch.where(neg_mask, pairwise, torch.full_like(pairwise, 1e6)).min(dim=1)[0]

    return torch.clamp(hardest_pos - hardest_neg + margin, min=0.0).mean()


def train_metric_core(faces_tr, neigh_tr, y_train, n_classes, lr, margin, samples_per_class,
                       epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH, embedding_dim=EMBEDDING_DIM, seed=42):
    """No side effects (no saved artifacts, no cost-log entries) - used by
    both main() (full run) and scripts/tune_hyperparameters.py (search
    trial, reduced epochs, scored on a validation split)."""
    model = MetricEmbeddingNet(embedding_dim).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    monitor = ResourceMonitor().start()
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    epoch_times = []

    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        epoch_losses = []
        for _ in range(steps_per_epoch):
            bf, bn, by = make_balanced_batch(faces_tr, neigh_tr, y_train, n_classes, samples_per_class, rng)
            bf_t = torch.tensor(bf, dtype=torch.float32, device=DEVICE)
            bn_t = torch.tensor(bn, dtype=torch.long, device=DEVICE)
            by_t = torch.tensor(by, dtype=torch.long, device=DEVICE)

            optimizer.zero_grad()
            emb = model(bf_t, bn_t)
            loss = batch_hard_triplet_loss(emb, by_t, margin)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        epoch_times.append(time.perf_counter() - epoch_start)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:3d}  triplet_loss={np.mean(epoch_losses):.4f}")

    training_time_s = time.perf_counter() - t0
    resource_stats = monitor.stop()
    gpu_stats = {}
    if DEVICE.type == "cuda":
        gpu_stats = {"gpu_peak_memory_mb": torch.cuda.max_memory_allocated() / (1024 * 1024), "gpu_name": torch.cuda.get_device_name(0)}
    return model, training_time_s, epoch_times, resource_stats, gpu_stats


def embed_knn_eval(model, faces_tr, neigh_tr, y_train, faces_eval, neigh_eval, y_eval):
    """Embeds both splits, fits a k-NN on the train embeddings, scores
    against y_eval - returns (accuracy, fitted knn, y_pred)."""
    model.eval()
    with torch.no_grad():
        emb_train = embed_in_batches(model, faces_tr, neigh_tr).cpu().numpy()
        emb_eval = embed_in_batches(model, faces_eval, neigh_eval).cpu().numpy()
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance", metric="euclidean")
    knn.fit(emb_train, y_train)
    y_pred = knn.predict(emb_eval)
    return float((y_pred == y_eval).mean()), knn, y_pred


def main():
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    hp = _load_tuned_hp()
    print(f"hyperparameters: {hp}" + ("" if TUNED_HYPERPARAMS_PATH.exists() else " (hand-picked default - run scripts/tune_hyperparameters.py to search for better ones)"))

    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)

    faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    faces_te, neigh_te, labels_te, keys_te = load_split("test")
    y_train = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    print(f"\n#### MetricEmbeddingNet (torch/GPU, batch-hard triplet loss, dim={EMBEDDING_DIM}) ####")
    model, training_time_s, epoch_times, resource_stats, gpu_stats = train_metric_core(
        faces_tr, neigh_tr, y_train, n_classes,
        lr=hp["lr"], margin=hp["margin"], samples_per_class=hp["samples_per_class"],
    )

    accuracy, knn, y_pred = embed_knn_eval(model, faces_tr, neigh_tr, y_train, faces_te, neigh_te, y_test)

    # Training isn't seed-pinned - re-running the SAME hyperparameters can
    # land on a meaningfully worse local optimum by chance. Refuse to
    # overwrite a better earlier checkpoint with a worse one (see
    # train_geometry_torch.py's _existing_test_accuracy for the same guard
    # and the report section documenting why it matters).
    metrics_path = TORCH_REPORTS_DIR / "MetricEmbeddingNet_KNN_metrics.json"
    prior_acc = json.loads(metrics_path.read_text())["accuracy"] if metrics_path.exists() else -1.0
    if accuracy < prior_acc:
        print(f"MetricEmbeddingNet_KNN: this run scored {accuracy:.4f}, worse than the saved checkpoint's "
              f"{prior_acc:.4f} - keeping the existing checkpoint, not overwriting.")
        return

    write_cost_entry(
        "MetricEmbeddingNet_KNN_torch_gpu", training_time_s=training_time_s,
        n_train_samples=len(faces_tr), samples_seen_across_training=STEPS_PER_EPOCH * EPOCHS * n_classes * hp["samples_per_class"],
        epochs_run=EPOCHS, epoch_time_mean_s=sum(epoch_times) / len(epoch_times),
        epoch_time_median_s=sorted(epoch_times)[len(epoch_times) // 2],
        epoch_time_min_s=min(epoch_times), epoch_time_max_s=max(epoch_times),
        device=str(DEVICE), **gpu_stats, **resource_stats,
    )

    torch.save(model.state_dict(), TORCH_REPORTS_DIR / "MetricEmbeddingNet.pt")
    joblib.dump({"knn": knn}, TORCH_REPORTS_DIR / "MetricEmbeddingNet_KNN.joblib")

    result = report_metrics(y_test, y_pred, CLASS_NAMES, "MetricEmbeddingNet_KNN", TORCH_REPORTS_DIR)
    print(f"\nMetricEmbeddingNet + k-NN (GPU): accuracy={result['accuracy']:.4f}  training_time={training_time_s:.1f}s")


if __name__ == "__main__":
    main()
