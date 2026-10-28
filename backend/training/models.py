"""Our own geometry-learning architectures for BIM element classification.

Two branches take conceptual inspiration from the IFCNet benchmark's DGCNN
and MeshNet (see the referenced ifcnet-models repo for the originals), but
are independent implementations built for this project's own data shapes
and scale - no code from that repo is reused.

  - PointEdgeNet: point-cloud branch. Dynamically re-computes a k-NN graph
    at each block (DGCNN's core idea - the graph topology evolves as
    learned features evolve) and aggregates local edge features with a
    shared MLP + max-pool (a simplified EdgeConv).

  - MeshFaceNet: mesh branch. Splits each face into a spatial descriptor
    (center position) and a structural descriptor (corner-rotation MLP +
    neighbor-normal correlation), then aggregates structural features over
    the fixed face-adjacency graph (MeshNet's core idea - spatial and
    structural information are processed in separate, later-fused streams).

  - TabularMLP: a small MLP over the engineered scalar features already
    extracted into the Parquet (the "handful of features that may already
    near-perfectly separate these classes" baseline).

  - FusionNet: concatenates the TabularMLP embedding with the MeshFaceNet
    embedding before the classifier head - the "own architecture" that
    isn't in either reference paper.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from keras import saving as keras_saving


# --------------------------------------------------------------- shared ---

def _mlp_block(x, units: int, name: str):
    x = layers.Dense(units, use_bias=False, name=f"{name}_dense")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.LeakyReLU(negative_slope=0.2, name=f"{name}_act")(x)


def _knn_indices(points: tf.Tensor, k: int) -> tf.Tensor:
    """points: (B, N, C) -> (B, N, k) indices of the k nearest points
    (by Euclidean distance in feature space), including self."""
    r = tf.reduce_sum(points * points, axis=-1, keepdims=True)
    inner = tf.matmul(points, points, transpose_b=True)
    neg_sq_dist = -(r - 2 * inner + tf.transpose(r, [0, 2, 1]))
    _, idx = tf.math.top_k(neg_sq_dist, k=k)
    return idx


def _gather_neighbors(features: tf.Tensor, idx: tf.Tensor) -> tf.Tensor:
    """features: (B, N, C), idx: (B, N, k) -> (B, N, k, C)."""
    return tf.gather(features, idx, axis=1, batch_dims=1)


@keras_saving.register_keras_serializable(package="buvis_training")
class EdgeConvBlock(layers.Layer):
    """One DGCNN-style dynamic edge-convolution block: build a k-NN graph
    on the current per-point features, encode (neighbor - center, center)
    through a shared MLP, and max-pool over the k neighbors."""

    def __init__(self, units: int, k: int = 20, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.k = k
        self.dense = layers.Dense(units, use_bias=False)
        self.bn = layers.BatchNormalization()
        self.act = layers.LeakyReLU(negative_slope=0.2)

    def call(self, x):
        idx = _knn_indices(x, self.k)
        neighbors = _gather_neighbors(x, idx)
        center = tf.expand_dims(x, axis=2)
        center_tiled = tf.tile(center, [1, 1, self.k, 1])
        edge_features = tf.concat([neighbors - center_tiled, center_tiled], axis=-1)
        y = self.dense(edge_features)
        y = self.bn(y)
        y = self.act(y)
        return tf.reduce_max(y, axis=2)


def build_point_edge_net(n_points: int, n_classes: int, dropout: float = 0.5) -> keras.Model:
    inputs = keras.Input(shape=(n_points, 3), name="points")

    x1 = EdgeConvBlock(64, name="edge1")(inputs)
    x2 = EdgeConvBlock(64, name="edge2")(x1)
    x3 = EdgeConvBlock(128, name="edge3")(x2)
    x4 = EdgeConvBlock(256, name="edge4")(x3)

    concat = layers.Concatenate()([x1, x2, x3, x4])
    emb = _mlp_block(concat, 512, "point_fuse")

    max_pool = layers.GlobalMaxPooling1D()(emb)
    avg_pool = layers.GlobalAveragePooling1D()(emb)
    pooled = layers.Concatenate(name="point_embedding")([max_pool, avg_pool])

    y = layers.Dense(256, activation="relu")(pooled)
    y = layers.Dropout(dropout)(y)
    y = layers.Dense(128, activation="relu")(y)
    y = layers.Dropout(dropout)(y)
    outputs = layers.Dense(n_classes, activation="softmax")(y)

    return keras.Model(inputs, outputs, name="PointEdgeNet")


@keras_saving.register_keras_serializable(package="buvis_training")
class FaceRotateBlock(layers.Layer):
    """MeshNet-style structural descriptor: averages a shared MLP over the
    3 cyclic rotations of a face's (center-relative) corner pairs, so the
    result doesn't depend on which corner was listed first."""

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = layers.Dense(units, use_bias=False)
        self.bn1 = layers.BatchNormalization()
        self.act1 = layers.ReLU()

    def call(self, corners_rel):
        # corners_rel: (B, F, 9) = [c0(3), c1(3), c2(3)] relative to face center
        c0, c1, c2 = corners_rel[..., 0:3], corners_rel[..., 3:6], corners_rel[..., 6:9]
        pairs = [tf.concat([c0, c1], -1), tf.concat([c1, c2], -1), tf.concat([c2, c0], -1)]
        outs = [self.act1(self.bn1(self.dense1(p))) for p in pairs]
        return tf.reduce_mean(tf.stack(outs, axis=0), axis=0)


@keras_saving.register_keras_serializable(package="buvis_training")
class SplitFaceFeatures(layers.Layer):
    """Splits the raw (B, F, 15) face tensor into centers (3), corners
    relative to the face center (9), and normals (3). Any raw tf op that
    touches a Functional-API KerasTensor has to live inside a Layer's
    call() in Keras 3 - this is what every helper below is for."""

    def call(self, face_input):
        centers = face_input[..., 0:3]
        corners = face_input[..., 3:12]
        normals = face_input[..., 12:15]
        corners_rel = corners - tf.tile(centers, [1, 1, 3])
        return centers, corners_rel, normals


@keras_saving.register_keras_serializable(package="buvis_training")
class NeighborNormalDiff(layers.Layer):
    """Average difference between a face's normal and its (up to 3)
    adjacent faces' normals - a simplified stand-in for MeshNet's Gaussian
    kernel correlation, capturing local curvature/concavity."""

    def call(self, inputs):
        normals, neighbor_index = inputs
        neighbor_normals = _gather_neighbors(normals, neighbor_index)  # (B, F, 3, 3)
        own_tiled = tf.tile(tf.expand_dims(normals, 2), [1, 1, 3, 1])
        return tf.reduce_mean(neighbor_normals - own_tiled, axis=2)


@keras_saving.register_keras_serializable(package="buvis_training")
class NeighborMaxAggregate(layers.Layer):
    """MeshNet-style structural aggregation: max over a face's own feature
    and its (up to 3) neighbors' features, following the fixed
    face-adjacency graph."""

    def call(self, inputs):
        structural_fea, neighbor_index = inputs
        neighbor_struct = _gather_neighbors(structural_fea, neighbor_index)
        self_struct = tf.expand_dims(structural_fea, 2)
        return tf.reduce_max(tf.concat([self_struct, neighbor_struct], axis=2), axis=2)


def build_mesh_face_net(n_faces: int, n_classes: int, dropout: float = 0.5, return_embedding: bool = False):
    face_input = keras.Input(shape=(n_faces, 15), name="faces")
    neighbor_input = keras.Input(shape=(n_faces, 3), name="neighbors", dtype="int32")

    centers, corners_rel, normals = SplitFaceFeatures(name="split_face")(face_input)

    spatial = _mlp_block(centers, 64, "spatial")

    structural_corner = FaceRotateBlock(64, name="face_rotate")(corners_rel)
    normal_diff = NeighborNormalDiff(name="normal_diff")([normals, neighbor_input])
    structural_normal = _mlp_block(normal_diff, 32, "normal_corr")
    structural = layers.Concatenate()([structural_corner, structural_normal, normals])
    structural = _mlp_block(structural, 131, "structural")

    def mesh_conv(spatial_fea, structural_fea, out_spatial, out_structural, name):
        combined = layers.Concatenate()([spatial_fea, structural_fea])
        new_spatial = _mlp_block(combined, out_spatial, f"{name}_combine")

        agg = NeighborMaxAggregate(name=f"{name}_neighbor_agg")([structural_fea, neighbor_input])
        new_structural = _mlp_block(agg, out_structural, f"{name}_agg")
        return new_spatial, new_structural

    spatial1, structural1 = mesh_conv(spatial, structural, 256, 256, "conv1")
    spatial2, structural2 = mesh_conv(spatial1, structural1, 512, 512, "conv2")

    fused = _mlp_block(layers.Concatenate()([spatial2, structural2]), 1024, "fusion")
    concat_all = layers.Concatenate()([spatial1, spatial2, fused])
    fea = _mlp_block(concat_all, 1024, "concat_mlp")
    embedding = layers.GlobalMaxPooling1D(name="mesh_embedding")(fea)

    if return_embedding:
        return keras.Model([face_input, neighbor_input], embedding, name="MeshFaceNetEmbedding")

    y = layers.Dense(512, activation="relu")(embedding)
    y = layers.Dropout(dropout)(y)
    y = layers.Dense(256, activation="relu")(y)
    y = layers.Dropout(dropout)(y)
    outputs = layers.Dense(n_classes, activation="softmax")(y)

    return keras.Model([face_input, neighbor_input], outputs, name="MeshFaceNet")


def build_tabular_mlp(n_features: int, n_classes: int, dropout: float = 0.3, return_embedding: bool = False):
    inputs = keras.Input(shape=(n_features,), name="tabular")
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu")(x)
    embedding = layers.BatchNormalization(name="tabular_embedding")(x)

    if return_embedding:
        return keras.Model(inputs, embedding, name="TabularMLPEmbedding")

    y = layers.Dropout(dropout)(embedding)
    outputs = layers.Dense(n_classes, activation="softmax")(y)
    return keras.Model(inputs, outputs, name="TabularMLP")


def build_point_net(n_points: int, n_classes: int, dropout: float = 0.5) -> keras.Model:
    """Vanilla PointNet: per-point shared MLP -> global max-pool. No
    dynamic graph, no neighbor lookup at all - the deliberately simple
    baseline that tells us how much PointEdgeNet's k-NN EdgeConv actually
    buys over "just look at each point independently and pool"."""
    inputs = keras.Input(shape=(n_points, 3), name="points")

    x = _mlp_block(inputs, 64, "pn_mlp1")
    x = _mlp_block(x, 64, "pn_mlp2")
    x = _mlp_block(x, 64, "pn_mlp3")
    x = _mlp_block(x, 128, "pn_mlp4")
    x = _mlp_block(x, 256, "pn_mlp5")

    embedding = layers.GlobalMaxPooling1D(name="point_net_embedding")(x)

    y = layers.Dense(256, activation="relu")(embedding)
    y = layers.Dropout(dropout)(y)
    y = layers.Dense(128, activation="relu")(y)
    y = layers.Dropout(dropout)(y)
    outputs = layers.Dense(n_classes, activation="softmax")(y)

    return keras.Model(inputs, outputs, name="PointNet")


@keras_saving.register_keras_serializable(package="buvis_training")
class MeshGATAggregate(layers.Layer):
    """Attention-weighted upgrade of NeighborMaxAggregate: instead of always
    taking the max over a face's (up to 3) adjacent faces, learns a scalar
    attention score per neighbor (a GAT-style additive attention) and
    aggregates with a weighted sum - lets the model decide an end-face
    neighbor and a side-face neighbor shouldn't always count equally."""

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.attn_dense = layers.Dense(1, use_bias=False)
        self.feat_dense = layers.Dense(units, use_bias=False)

    def call(self, inputs):
        structural_fea, neighbor_index = inputs
        neighbor_struct = _gather_neighbors(structural_fea, neighbor_index)  # (B, F, 3, C)
        self_struct = tf.expand_dims(structural_fea, 2)  # (B, F, 1, C)
        self_tiled = tf.tile(self_struct, [1, 1, 3, 1])

        combined = tf.concat([self_tiled, neighbor_struct], axis=-1)
        scores = self.attn_dense(combined)  # (B, F, 3, 1)
        weights = tf.nn.softmax(scores, axis=2)

        projected = self.feat_dense(neighbor_struct)  # (B, F, 3, units)
        return tf.reduce_sum(weights * projected, axis=2)


def build_mesh_gat_net(n_faces: int, n_classes: int, dropout: float = 0.5) -> keras.Model:
    """MeshFaceNet with its fixed neighbor-max aggregation swapped for
    learned attention (MeshGATAggregate) - same spatial/structural split,
    same face-adjacency graph, different aggregation rule."""
    face_input = keras.Input(shape=(n_faces, 15), name="faces")
    neighbor_input = keras.Input(shape=(n_faces, 3), name="neighbors", dtype="int32")

    centers, corners_rel, normals = SplitFaceFeatures(name="split_face")(face_input)

    spatial = _mlp_block(centers, 64, "gat_spatial")

    structural_corner = FaceRotateBlock(64, name="gat_face_rotate")(corners_rel)
    normal_diff = NeighborNormalDiff(name="gat_normal_diff")([normals, neighbor_input])
    structural_normal = _mlp_block(normal_diff, 32, "gat_normal_corr")
    structural = layers.Concatenate()([structural_corner, structural_normal, normals])
    structural = _mlp_block(structural, 131, "gat_structural")

    def mesh_conv(spatial_fea, structural_fea, out_spatial, out_structural, name):
        combined = layers.Concatenate()([spatial_fea, structural_fea])
        new_spatial = _mlp_block(combined, out_spatial, f"{name}_combine")

        agg = MeshGATAggregate(out_structural, name=f"{name}_gat_agg")([structural_fea, neighbor_input])
        new_structural = _mlp_block(agg, out_structural, f"{name}_agg")
        return new_spatial, new_structural

    spatial1, structural1 = mesh_conv(spatial, structural, 256, 256, "gat_conv1")
    spatial2, structural2 = mesh_conv(spatial1, structural1, 512, 512, "gat_conv2")

    fused = _mlp_block(layers.Concatenate()([spatial2, structural2]), 1024, "gat_fusion")
    concat_all = layers.Concatenate()([spatial1, spatial2, fused])
    fea = _mlp_block(concat_all, 1024, "gat_concat_mlp")
    embedding = layers.GlobalMaxPooling1D(name="mesh_gat_embedding")(fea)

    y = layers.Dense(512, activation="relu")(embedding)
    y = layers.Dropout(dropout)(y)
    y = layers.Dense(256, activation="relu")(y)
    y = layers.Dropout(dropout)(y)
    outputs = layers.Dense(n_classes, activation="softmax")(y)

    return keras.Model([face_input, neighbor_input], outputs, name="MeshGAT")


@keras_saving.register_keras_serializable(package="buvis_training")
class FarthestPointSample(layers.Layer):
    """Iterative farthest-point sampling: picks n_centroids points that
    spread out as much as possible, so the hierarchy's receptive fields
    cover the whole shape rather than clustering near wherever point #0
    happened to land. Returns (B, n_centroids) indices into the input."""

    def __init__(self, n_centroids: int, **kwargs):
        super().__init__(**kwargs)
        self.n_centroids = n_centroids

    def call(self, xyz):
        b = tf.shape(xyz)[0]
        n = tf.shape(xyz)[1]
        idx0 = tf.zeros((b,), dtype=tf.int32)
        dist = tf.fill((b, n), 1e10)
        indices = tf.TensorArray(dtype=tf.int32, size=self.n_centroids)

        def body(i, farthest, dist, indices):
            indices = indices.write(i, farthest)
            centroid = tf.gather(xyz, farthest, axis=1, batch_dims=1)  # (B, 3)
            centroid = tf.expand_dims(centroid, 1)
            d = tf.reduce_sum((xyz - centroid) ** 2, axis=-1)
            dist = tf.minimum(dist, d)
            farthest = tf.argmax(dist, axis=-1, output_type=tf.int32)
            return i + 1, farthest, dist, indices

        _, _, _, indices = tf.while_loop(
            lambda i, *_: i < self.n_centroids,
            body,
            [tf.constant(0), idx0, dist, indices],
        )
        return tf.transpose(indices.stack())  # (B, n_centroids)


@keras_saving.register_keras_serializable(package="buvis_training")
class SetAbstractionBlock(layers.Layer):
    """One PointNet++ set-abstraction level: farthest-point-sample
    n_centroids from the input, group each centroid's k nearest neighbors
    (kNN as a tractable stand-in for ball-query), encode (neighbor_xyz -
    centroid_xyz, neighbor_features) through a shared MLP, and max-pool
    over the k neighbors - the same "learn local structure, summarize with
    a symmetric pool" idea as EdgeConvBlock, but centered on a shrinking
    set of spatial centroids rather than every point."""

    def __init__(self, n_centroids: int, k: int, units: int, **kwargs):
        super().__init__(**kwargs)
        self.n_centroids = n_centroids
        self.k = k
        self.units = units
        self.fps = FarthestPointSample(n_centroids)
        self.dense = layers.Dense(units, use_bias=False)
        self.bn = layers.BatchNormalization()
        self.act = layers.LeakyReLU(negative_slope=0.2)

    def call(self, inputs):
        xyz, features = inputs  # xyz: (B, N, 3), features: (B, N, C)
        centroid_idx = self.fps(xyz)  # (B, n_centroids)
        centroid_xyz = tf.gather(xyz, centroid_idx, axis=1, batch_dims=1)  # (B, nc, 3)

        knn_idx = _knn_indices_cross(centroid_xyz, xyz, self.k)  # (B, nc, k)
        neighbor_xyz = tf.gather(xyz, knn_idx, axis=1, batch_dims=1)  # (B, nc, k, 3)
        neighbor_feat = tf.gather(features, knn_idx, axis=1, batch_dims=1)  # (B, nc, k, C)

        rel_xyz = neighbor_xyz - tf.expand_dims(centroid_xyz, 2)
        combined = tf.concat([rel_xyz, neighbor_feat], axis=-1)

        y = self.act(self.bn(self.dense(combined)))
        new_features = tf.reduce_max(y, axis=2)  # (B, nc, units)
        return centroid_xyz, new_features


def _knn_indices_cross(query: tf.Tensor, source: tf.Tensor, k: int) -> tf.Tensor:
    """query: (B, Q, 3), source: (B, N, 3) -> (B, Q, k) indices into source
    of each query point's k nearest source points."""
    q_sq = tf.reduce_sum(query * query, axis=-1, keepdims=True)  # (B, Q, 1)
    s_sq = tf.reduce_sum(source * source, axis=-1, keepdims=True)  # (B, N, 1)
    inner = tf.matmul(query, source, transpose_b=True)  # (B, Q, N)
    neg_sq_dist = -(q_sq - 2 * inner + tf.transpose(s_sq, [0, 2, 1]))
    _, idx = tf.math.top_k(neg_sq_dist, k=k)
    return idx


def build_point_net2(n_points: int, n_classes: int, dropout: float = 0.5) -> keras.Model:
    """Simplified PointNet++: two hierarchical set-abstraction levels
    (512 -> 128 -> 32 centroids) instead of one flat per-point MLP, so
    local neighborhoods are encoded before being pooled - PointNet's
    "ignore locality" weakness is exactly what this is meant to fix, and
    what EdgeConvBlock also fixes a different way (dynamic feature-space
    graph vs. this fixed spatial hierarchy)."""
    inputs = keras.Input(shape=(n_points, 3), name="points")

    xyz0 = inputs
    feat0 = _mlp_block(inputs, 32, "sa0_lift")

    xyz1, feat1 = SetAbstractionBlock(128, 16, 128, name="sa1")([xyz0, feat0])
    xyz2, feat2 = SetAbstractionBlock(32, 16, 256, name="sa2")([xyz1, feat1])

    embedding = layers.GlobalMaxPooling1D(name="point_net2_embedding")(feat2)

    y = layers.Dense(256, activation="relu")(embedding)
    y = layers.Dropout(dropout)(y)
    y = layers.Dense(128, activation="relu")(y)
    y = layers.Dropout(dropout)(y)
    outputs = layers.Dense(n_classes, activation="softmax")(y)

    return keras.Model(inputs, outputs, name="PointNet2")


def build_voxel_net(resolution: int, n_classes: int, dropout: float = 0.4) -> keras.Model:
    """Small 3D-CNN over a binary occupancy grid - the volumetric
    alternative to surface-based point/mesh representations. Where
    PointEdgeNet/MeshFaceNet/PointNet(2) only ever see the boundary
    surface, 3D convs see the shape's spatial footprint directly, which
    should help on bulky/blocky elements (Pile cap, Footing-like Slabs)
    and may blur thin planar elements (Window, Door) at this resolution."""
    inputs = keras.Input(shape=(resolution, resolution, resolution, 1), name="voxels")

    x = layers.Conv3D(16, 3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling3D(2)(x)
    x = layers.Conv3D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling3D(2)(x)
    x = layers.Conv3D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling3D(name="voxel_embedding")(x)

    y = layers.Dense(128, activation="relu")(x)
    y = layers.Dropout(dropout)(y)
    outputs = layers.Dense(n_classes, activation="softmax")(y)

    return keras.Model(inputs, outputs, name="VoxelCNN")


def build_mv_net(n_views: int, resolution: int, n_classes: int, dropout: float = 0.4) -> keras.Model:
    """Multi-view CNN: a single shared 2D-CNN backbone runs independently
    on each of the n_views depth images, then the per-view embeddings are
    max-pooled into one shape descriptor (MVCNN's core idea - "the view
    that best shows the discriminating feature should dominate the
    pooled signal", since max-pool picks it out regardless of which of
    the n_views it came from)."""
    view_input = keras.Input(shape=(resolution, resolution, 1), name="single_view")
    v = layers.Conv2D(16, 3, padding="same", activation="relu")(view_input)
    v = layers.MaxPooling2D(2)(v)
    v = layers.Conv2D(32, 3, padding="same", activation="relu")(v)
    v = layers.MaxPooling2D(2)(v)
    v = layers.Conv2D(64, 3, padding="same", activation="relu")(v)
    v = layers.BatchNormalization()(v)
    v = layers.GlobalAveragePooling2D()(v)
    backbone = keras.Model(view_input, v, name="mv_backbone")

    views_input = keras.Input(shape=(n_views, resolution, resolution, 1), name="views")
    per_view = layers.TimeDistributed(backbone, name="per_view_embed")(views_input)
    embedding = layers.GlobalMaxPooling1D(name="mv_embedding")(per_view)

    y = layers.Dense(128, activation="relu")(embedding)
    y = layers.Dropout(dropout)(y)
    outputs = layers.Dense(n_classes, activation="softmax")(y)

    return keras.Model(views_input, outputs, name="MVCNN")


@keras_saving.register_keras_serializable(package="buvis_training")
class L2Normalize(layers.Layer):
    """Plain `layers.Lambda(lambda t: tf.math.l2_normalize(...))` trips
    Keras 3's safe-deserialization guard against arbitrary python lambdas
    on load - a proper Layer subclass (same fix pattern as every other
    raw-tf-op wrapper in this file) sidesteps that entirely."""

    def call(self, x):
        return tf.math.l2_normalize(x, axis=-1)


def build_metric_embedding_net(n_faces: int, embedding_dim: int = 64) -> keras.Model:
    """Reuses the MeshFaceNet backbone but stops at an L2-normalized
    embedding instead of a softmax head, for triplet-loss training (see
    training/train_metric.py). An L2-normalized embedding is what lets
    "distance" mean the same thing (cosine-like) everywhere in the space,
    which both the triplet loss and downstream k-NN classification need."""
    face_input = keras.Input(shape=(n_faces, 15), name="faces")
    neighbor_input = keras.Input(shape=(n_faces, 3), name="neighbors", dtype="int32")

    mesh_embed_model = build_mesh_face_net(n_faces, 2, return_embedding=True)
    raw_embedding = mesh_embed_model([face_input, neighbor_input])
    projected = layers.Dense(embedding_dim, name="metric_projection")(raw_embedding)
    normalized = L2Normalize(name="l2_normalize")(projected)

    return keras.Model([face_input, neighbor_input], normalized, name="MetricEmbeddingNet")


def build_fusion_net(n_faces: int, n_features: int, n_classes: int, dropout: float = 0.4) -> keras.Model:
    """Our own architecture: fuses the MeshFaceNet geometry embedding with
    the TabularMLP engineered-feature embedding before classifying. Neither
    reference paper does this - both are geometry-only."""
    face_input = keras.Input(shape=(n_faces, 15), name="faces")
    neighbor_input = keras.Input(shape=(n_faces, 3), name="neighbors", dtype="int32")
    tabular_input = keras.Input(shape=(n_features,), name="tabular")

    mesh_embed_model = build_mesh_face_net(n_faces, n_classes, return_embedding=True)
    tabular_embed_model = build_tabular_mlp(n_features, n_classes, return_embedding=True)

    mesh_embedding = mesh_embed_model([face_input, neighbor_input])
    tabular_embedding = tabular_embed_model(tabular_input)

    fused = layers.Concatenate(name="fused_embedding")([mesh_embedding, tabular_embedding])
    y = layers.Dense(256, activation="relu")(fused)
    y = layers.Dropout(dropout)(y)
    y = layers.Dense(128, activation="relu")(y)
    y = layers.Dropout(dropout)(y)
    outputs = layers.Dense(n_classes, activation="softmax")(y)

    return keras.Model([face_input, neighbor_input, tabular_input], outputs, name="FusionNet")
