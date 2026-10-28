"""GPU training for MetricEmbeddingNet (PyTorch port), batch-hard triplet
loss - same algorithm, batching, and hyperparameters as train_metric.py's
Keras version, just on CUDA instead of CPU."""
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAMPLES_PER_CLASS = 6
EMBEDDING_DIM = 64
MARGIN = 0.3
EPOCHS = 50
STEPS_PER_EPOCH = 20
LR = 1e-3


def load_split(name):
    d = np.load(TENSOR_DIR / f"{name}.npz", allow_pickle=True)
    return d["faces"], d["neighbors"], d["labels"], d["keys"]


def make_balanced_batch(faces, neighbors, y, n_classes, rng):
    idx_by_class = [np.where(y == c)[0] for c in range(n_classes)]
    chosen = []
    for class_idx in idx_by_class:
        if len(class_idx) == 0:
            continue
        pick = rng.choice(class_idx, size=min(SAMPLES_PER_CLASS, len(class_idx)), replace=len(class_idx) < SAMPLES_PER_CLASS)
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


def main():
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))

    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)

    faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    faces_te, neigh_te, labels_te, keys_te = load_split("test")
    y_train = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    model = MetricEmbeddingNet(EMBEDDING_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(42)

    print(f"\n#### MetricEmbeddingNet (torch/GPU, batch-hard triplet loss, dim={EMBEDDING_DIM}) ####")
    monitor = ResourceMonitor().start()
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    epoch_times = []

    for epoch in range(EPOCHS):
        epoch_start = time.perf_counter()
        model.train()
        epoch_losses = []
        for _ in range(STEPS_PER_EPOCH):
            bf, bn, by = make_balanced_batch(faces_tr, neigh_tr, y_train, n_classes, rng)
            bf_t = torch.tensor(bf, dtype=torch.float32, device=DEVICE)
            bn_t = torch.tensor(bn, dtype=torch.long, device=DEVICE)
            by_t = torch.tensor(by, dtype=torch.long, device=DEVICE)

            optimizer.zero_grad()
            emb = model(bf_t, bn_t)
            loss = batch_hard_triplet_loss(emb, by_t, MARGIN)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        epoch_times.append(time.perf_counter() - epoch_start)
        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            print(f"epoch {epoch:3d}  triplet_loss={np.mean(epoch_losses):.4f}")

    training_time_s = time.perf_counter() - t0
    resource_stats = monitor.stop()
    gpu_stats = {}
    if DEVICE.type == "cuda":
        gpu_stats = {"gpu_peak_memory_mb": torch.cuda.max_memory_allocated() / (1024 * 1024), "gpu_name": torch.cuda.get_device_name(0)}

    write_cost_entry(
        "MetricEmbeddingNet_KNN_torch_gpu", training_time_s=training_time_s,
        n_train_samples=len(faces_tr), samples_seen_across_training=STEPS_PER_EPOCH * EPOCHS * n_classes * SAMPLES_PER_CLASS,
        epochs_run=EPOCHS, epoch_time_mean_s=sum(epoch_times) / len(epoch_times),
        epoch_time_median_s=sorted(epoch_times)[len(epoch_times) // 2],
        epoch_time_min_s=min(epoch_times), epoch_time_max_s=max(epoch_times),
        device=str(DEVICE), **gpu_stats, **resource_stats,
    )

    torch.save(model.state_dict(), TORCH_REPORTS_DIR / "MetricEmbeddingNet.pt")

    model.eval()
    with torch.no_grad():
        emb_train = model(torch.tensor(faces_tr, dtype=torch.float32, device=DEVICE), torch.tensor(neigh_tr, dtype=torch.long, device=DEVICE)).cpu().numpy()
        emb_test = model(torch.tensor(faces_te, dtype=torch.float32, device=DEVICE), torch.tensor(neigh_te, dtype=torch.long, device=DEVICE)).cpu().numpy()

    knn = KNeighborsClassifier(n_neighbors=7, weights="distance", metric="euclidean")
    knn.fit(emb_train, y_train)
    y_pred = knn.predict(emb_test)
    joblib.dump({"knn": knn}, TORCH_REPORTS_DIR / "MetricEmbeddingNet_KNN.joblib")

    result = report_metrics(y_test, y_pred, CLASS_NAMES, "MetricEmbeddingNet_KNN", TORCH_REPORTS_DIR)
    print(f"\nMetricEmbeddingNet + k-NN (GPU): accuracy={result['accuracy']:.4f}  training_time={training_time_s:.1f}s")


if __name__ == "__main__":
    main()
