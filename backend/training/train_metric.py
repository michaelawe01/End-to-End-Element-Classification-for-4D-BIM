"""Trains a metric-learning embedding (MetricEmbeddingNet, see models.py)
with batch-hard triplet loss, then classifies by k-NN in the learned
embedding space rather than a softmax head.

Why this is a different thing worth having, not just another accuracy
number: a softmax classifier is only ever confident or not-confident about
the classes it was trained on. An embedding space has a notion of distance
everywhere - an element that lands far from every class centroid is
evidence of "this doesn't look like anything I've been trained on" (the
BuildingElementProxy/generic-misclassification problem flagged earlier),
and a new class can, in principle, be added later as a new centroid
without retraining the whole network. The trade-off is it needs balanced
batches and careful hard-mining to train well, and k-NN inference is
slower than a single forward pass.

Batch construction: each step samples every one of the 12 classes with
SAMPLES_PER_CLASS examples (so batch size = 12 * SAMPLES_PER_CLASS) -
batch-hard triplet mining needs several same-class examples per batch to
find a genuinely hard positive, and several other classes present to find
a genuinely hard negative.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf
from sklearn.neighbors import KNeighborsClassifier

from app.config import DATASET_DIR
from training.data import CLASS_NAMES, make_label_encoder
from training.evaluate import report_metrics
from training.instrumentation import ResourceMonitor, write_cost_entry
from training.models import build_metric_embedding_net

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"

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


def batch_hard_triplet_loss(embeddings, labels, margin):
    # embeddings: (B, D) L2-normalized -> squared euclidean in [0, 4]
    labels = tf.cast(labels, tf.int32)
    dist_sq = tf.reduce_sum(embeddings ** 2, axis=1, keepdims=True)
    pairwise = dist_sq - 2 * tf.matmul(embeddings, embeddings, transpose_b=True) + tf.transpose(dist_sq)
    pairwise = tf.maximum(pairwise, 0.0)

    same = tf.equal(tf.expand_dims(labels, 0), tf.expand_dims(labels, 1))
    eye = tf.eye(tf.shape(labels)[0], dtype=tf.bool)
    pos_mask = tf.logical_and(same, tf.logical_not(eye))
    neg_mask = tf.logical_not(same)

    hardest_pos = tf.reduce_max(tf.where(pos_mask, pairwise, 0.0), axis=1)
    hardest_neg = tf.reduce_min(tf.where(neg_mask, pairwise, 1e6), axis=1)

    return tf.reduce_mean(tf.nn.relu(hardest_pos - hardest_neg + margin))


def main():
    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)

    faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    faces_te, neigh_te, labels_te, keys_te = load_split("test")
    y_train = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    model = build_metric_embedding_net(faces_tr.shape[1], EMBEDDING_DIM)
    optimizer = tf.keras.optimizers.Adam(LR)
    rng = np.random.default_rng(42)

    print(f"\n#### MetricEmbeddingNet (batch-hard triplet loss, dim={EMBEDDING_DIM}) ####")
    monitor = ResourceMonitor().start()
    t0 = time.perf_counter()
    epoch_times = []
    for epoch in range(EPOCHS):
        epoch_start = time.perf_counter()
        epoch_losses = []
        for _ in range(STEPS_PER_EPOCH):
            bf, bn, by = make_balanced_batch(faces_tr, neigh_tr, y_train, n_classes, rng)
            with tf.GradientTape() as tape:
                emb = model([bf, bn], training=True)
                loss = batch_hard_triplet_loss(emb, by, MARGIN)
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            epoch_losses.append(float(loss))
        epoch_times.append(time.perf_counter() - epoch_start)
        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            print(f"epoch {epoch:3d}  triplet_loss={np.mean(epoch_losses):.4f}")
    training_time_s = time.perf_counter() - t0
    resource_stats = monitor.stop()

    n_train = STEPS_PER_EPOCH * EPOCHS * n_classes * SAMPLES_PER_CLASS  # total (batch) samples seen across training, not n_train rows - see note below
    write_cost_entry(
        "MetricEmbeddingNet_KNN", training_time_s=training_time_s,
        n_train_samples=len(faces_tr),
        samples_seen_across_training=n_train,
        note="triplet-loss training resamples balanced batches each step rather than one pass per epoch over n_train_samples, so samples_seen_across_training (batches x batch_size) is the more meaningful cost-per-sample denominator here",
        epochs_run=EPOCHS, epoch_time_mean_s=sum(epoch_times) / len(epoch_times),
        epoch_time_median_s=sorted(epoch_times)[len(epoch_times) // 2],
        epoch_time_min_s=min(epoch_times), epoch_time_max_s=max(epoch_times),
        **resource_stats,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(REPORTS_DIR / "MetricEmbeddingNet.keras")

    emb_train = model.predict([faces_tr, neigh_tr], verbose=0, batch_size=32)
    emb_test = model.predict([faces_te, neigh_te], verbose=0, batch_size=32)

    knn = KNeighborsClassifier(n_neighbors=7, weights="distance", metric="euclidean")
    knn.fit(emb_train, y_train)
    y_pred = knn.predict(emb_test)

    result = report_metrics(y_test, y_pred, CLASS_NAMES, "MetricEmbeddingNet_KNN", REPORTS_DIR)
    print(f"\nMetricEmbeddingNet + k-NN: accuracy={result['accuracy']:.4f}  balanced_accuracy={result['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
