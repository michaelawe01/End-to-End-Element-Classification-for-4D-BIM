"""PyTorch ports of every custom architecture in training/models.py -
same block structure, same channel sizes, same hyperparameters as the
Keras originals, so GPU-vs-CPU and PyTorch-vs-Keras comparisons are
apples-to-apples (same architecture, different backend), not a different
model wearing the same name.

Built because PyTorch's CUDA build has working GPU access on this machine
(confirmed live) while TensorFlow has no GPU path on native Windows at all
(Google dropped Windows GPU builds starting at TF 2.11, and the one
workaround - the DirectML plugin - is no longer published and never
supported this project's TF version anyway). The Keras versions remain
the ones backing BuvisDataExtractor/Elclassify; these are for GPU-accelerated
training and a direct CPU-vs-GPU cost comparison.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------- shared ---

def _mlp_block(in_dim: int, out_dim: int, negative_slope: float = 0.2) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim, bias=False),
        nn.BatchNorm1d(out_dim),
        nn.LeakyReLU(negative_slope),
    )


class PointwiseMLP(nn.Module):
    """Applies an (in_dim -> out_dim) Linear+BN+LeakyReLU independently at
    every position of a (B, N, in_dim) tensor - PyTorch's BatchNorm1d
    expects (B, C) or (B, C, N), so this just reshapes around it."""

    def __init__(self, in_dim: int, out_dim: int, negative_slope: float = 0.2):
        super().__init__()
        self.block = _mlp_block(in_dim, out_dim, negative_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        y = self.block(x.reshape(b * n, c))
        return y.reshape(b, n, -1)


def _knn_indices(x: torch.Tensor, k: int) -> torch.Tensor:
    """x: (B, N, C) -> (B, N, k) indices of the k nearest points by
    Euclidean distance in feature space, including self."""
    inner = -2 * torch.matmul(x, x.transpose(2, 1))
    xx = torch.sum(x ** 2, dim=-1, keepdim=True)
    neg_sq_dist = -xx - inner - xx.transpose(2, 1)
    idx = neg_sq_dist.topk(k=k, dim=-1)[1]
    return idx


def _knn_indices_cross(query: torch.Tensor, source: torch.Tensor, k: int) -> torch.Tensor:
    """query: (B, Q, 3), source: (B, N, 3) -> (B, Q, k) indices into source."""
    q_sq = torch.sum(query ** 2, dim=-1, keepdim=True)
    s_sq = torch.sum(source ** 2, dim=-1, keepdim=True)
    inner = torch.matmul(query, source.transpose(2, 1))
    neg_sq_dist = -q_sq + 2 * inner - s_sq.transpose(2, 1)
    idx = neg_sq_dist.topk(k=k, dim=-1)[1]
    return idx


def _gather_neighbors(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x: (B, N, C), idx: (B, Q, k) -> (B, Q, k, C)."""
    b, n, c = x.shape
    _, q, k = idx.shape
    idx_base = torch.arange(b, device=x.device).view(-1, 1, 1) * n
    flat_idx = (idx + idx_base).reshape(-1)
    flat_x = x.reshape(b * n, c)
    return flat_x[flat_idx].reshape(b, q, k, c)


# ----------------------------------------------------- PointEdgeNet ---

class EdgeConvBlock(nn.Module):
    def __init__(self, in_channels: int, units: int, k: int = 20):
        super().__init__()
        self.k = k
        self.linear = nn.Linear(in_channels * 2, units, bias=False)
        self.bn = nn.BatchNorm1d(units)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = _knn_indices(x, self.k)
        neighbors = _gather_neighbors(x, idx)  # (B, N, k, C)
        center = x.unsqueeze(2).expand(-1, -1, self.k, -1)
        edge_features = torch.cat([neighbors - center, center], dim=-1)  # (B, N, k, 2C)
        b, n, k, c2 = edge_features.shape
        y = self.linear(edge_features.reshape(-1, c2))
        y = self.bn(y)
        y = self.act(y).reshape(b, n, k, -1)
        return y.max(dim=2)[0]


class PointEdgeNet(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.5):
        super().__init__()
        self.edge1 = EdgeConvBlock(3, 64)
        self.edge2 = EdgeConvBlock(64, 64)
        self.edge3 = EdgeConvBlock(64, 128)
        self.edge4 = EdgeConvBlock(128, 256)
        self.fuse = PointwiseMLP(64 + 64 + 128 + 256, 512)
        self.head = nn.Sequential(
            nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        x1 = self.edge1(points)
        x2 = self.edge2(x1)
        x3 = self.edge3(x2)
        x4 = self.edge4(x3)
        concat = torch.cat([x1, x2, x3, x4], dim=-1)
        emb = self.fuse(concat)  # (B, N, 512)
        max_pool = emb.max(dim=1)[0]
        avg_pool = emb.mean(dim=1)
        pooled = torch.cat([max_pool, avg_pool], dim=-1)
        return self.head(pooled)


# ----------------------------------------------------------- PointNet ---

class PointNet(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.5):
        super().__init__()
        self.mlp = nn.Sequential(
            PointwiseMLP(3, 64), PointwiseMLP(64, 64), PointwiseMLP(64, 64),
            PointwiseMLP(64, 128), PointwiseMLP(128, 256),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        x = self.mlp(points)
        pooled = x.max(dim=1)[0]
        return self.head(pooled)


# ---------------------------------------------------------- PointNet2 ---

def _farthest_point_sample(xyz: torch.Tensor, n_centroids: int) -> torch.Tensor:
    b, n, _ = xyz.shape
    device = xyz.device
    centroids = torch.zeros(b, n_centroids, dtype=torch.long, device=device)
    distance = torch.full((b, n), 1e10, device=device)
    farthest = torch.zeros(b, dtype=torch.long, device=device)
    batch_idx = torch.arange(b, device=device)
    for i in range(n_centroids):
        centroids[:, i] = farthest
        centroid_xyz = xyz[batch_idx, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - centroid_xyz) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, dim=-1)[1]
    return centroids


class SetAbstractionBlock(nn.Module):
    def __init__(self, n_centroids: int, k: int, in_channels: int, units: int):
        super().__init__()
        self.n_centroids = n_centroids
        self.k = k
        self.linear = nn.Linear(3 + in_channels, units, bias=False)
        self.bn = nn.BatchNorm1d(units)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, xyz: torch.Tensor, features: torch.Tensor):
        centroid_idx = _farthest_point_sample(xyz, self.n_centroids)  # (B, nc)
        b = xyz.shape[0]
        batch_idx = torch.arange(b, device=xyz.device).unsqueeze(1)
        centroid_xyz = xyz[batch_idx, centroid_idx]  # (B, nc, 3)

        knn_idx = _knn_indices_cross(centroid_xyz, xyz, self.k)  # (B, nc, k)
        neighbor_xyz = _gather_neighbors(xyz, knn_idx)  # (B, nc, k, 3)
        neighbor_feat = _gather_neighbors(features, knn_idx)  # (B, nc, k, C)

        rel_xyz = neighbor_xyz - centroid_xyz.unsqueeze(2)
        combined = torch.cat([rel_xyz, neighbor_feat], dim=-1)
        bb, nc, k, c = combined.shape
        y = self.linear(combined.reshape(-1, c))
        y = self.act(self.bn(y)).reshape(bb, nc, k, -1)
        new_features = y.max(dim=2)[0]
        return centroid_xyz, new_features


class PointNet2(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.5):
        super().__init__()
        self.lift = PointwiseMLP(3, 32)
        self.sa1 = SetAbstractionBlock(128, 16, 32, 128)
        self.sa2 = SetAbstractionBlock(32, 16, 128, 256)
        self.head = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        xyz0 = points
        feat0 = self.lift(points)
        xyz1, feat1 = self.sa1(xyz0, feat0)
        xyz2, feat2 = self.sa2(xyz1, feat1)
        pooled = feat2.max(dim=1)[0]
        return self.head(pooled)


# --------------------------------------------------------- MeshFaceNet ---

class FaceRotateBlock(nn.Module):
    def __init__(self, units: int):
        super().__init__()
        self.linear = nn.Linear(6, units, bias=False)
        self.bn = nn.BatchNorm1d(units)
        self.act = nn.ReLU()

    def forward(self, corners_rel: torch.Tensor) -> torch.Tensor:
        c0, c1, c2 = corners_rel[..., 0:3], corners_rel[..., 3:6], corners_rel[..., 6:9]
        pairs = [torch.cat([c0, c1], -1), torch.cat([c1, c2], -1), torch.cat([c2, c0], -1)]
        b, f, _ = corners_rel.shape
        outs = []
        for p in pairs:
            y = self.linear(p.reshape(-1, 6))
            y = self.act(self.bn(y)).reshape(b, f, -1)
            outs.append(y)
        return torch.stack(outs, dim=0).mean(dim=0)


def _neighbor_normal_diff(normals: torch.Tensor, neighbor_index: torch.Tensor) -> torch.Tensor:
    neighbor_normals = _gather_neighbors(normals, neighbor_index)  # (B, F, 3, 3)
    own_tiled = normals.unsqueeze(2).expand(-1, -1, 3, -1)
    return (neighbor_normals - own_tiled).mean(dim=2)


def _neighbor_max_aggregate(structural_fea: torch.Tensor, neighbor_index: torch.Tensor) -> torch.Tensor:
    neighbor_struct = _gather_neighbors(structural_fea, neighbor_index)  # (B, F, 3, C)
    self_struct = structural_fea.unsqueeze(2)
    return torch.cat([self_struct, neighbor_struct], dim=2).max(dim=2)[0]


class MeshGATAggregate(nn.Module):
    def __init__(self, in_channels: int, units: int):
        super().__init__()
        self.attn = nn.Linear(in_channels * 2, 1, bias=False)
        self.feat = nn.Linear(in_channels, units, bias=False)

    def forward(self, structural_fea: torch.Tensor, neighbor_index: torch.Tensor) -> torch.Tensor:
        neighbor_struct = _gather_neighbors(structural_fea, neighbor_index)  # (B, F, 3, C)
        self_tiled = structural_fea.unsqueeze(2).expand(-1, -1, 3, -1)
        combined = torch.cat([self_tiled, neighbor_struct], dim=-1)
        scores = self.attn(combined)  # (B, F, 3, 1)
        weights = F.softmax(scores, dim=2)
        projected = self.feat(neighbor_struct)  # (B, F, 3, units)
        return (weights * projected).sum(dim=2)


class _MeshBackbone(nn.Module):
    """Shared spatial/structural split + 2 mesh-conv blocks, used by both
    MeshFaceNet (fixed max-pool aggregation) and MeshGAT (learned
    attention aggregation) - the `use_attention` flag is the only
    difference between the two, mirroring the Keras versions exactly."""

    def __init__(self, use_attention: bool = False):
        super().__init__()
        self.use_attention = use_attention
        self.spatial0 = PointwiseMLP(3, 64)
        self.face_rotate = FaceRotateBlock(64)
        self.normal_corr = PointwiseMLP(3, 32)
        self.structural0 = PointwiseMLP(64 + 32 + 3, 131)

        self.combine1 = PointwiseMLP(64 + 131, 256)
        self.combine2 = PointwiseMLP(256 + 256, 512)
        if use_attention:
            # MeshGATAggregate already projects structural_fea -> units
            # internally (its own nn.Linear), so the post-agg MLP here is
            # units -> units (a second transform), not in_dim -> units.
            self.agg1 = MeshGATAggregate(131, 256)
            self.agg2 = MeshGATAggregate(256, 512)
            self.agg1_mlp = PointwiseMLP(256, 256)
            self.agg2_mlp = PointwiseMLP(512, 512)
        else:
            # _neighbor_max_aggregate preserves structural_fea's dim
            # (just a max over neighbors, no projection), so the post-agg
            # MLP here does the in_dim -> units projection itself.
            self.agg1_mlp = PointwiseMLP(131, 256)
            self.agg2_mlp = PointwiseMLP(256, 512)

        self.fusion = PointwiseMLP(512 + 512, 1024)
        self.concat_mlp = PointwiseMLP(256 + 512 + 1024, 1024)

    def forward(self, faces: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        centers = faces[..., 0:3]
        corners = faces[..., 3:12]
        normals = faces[..., 12:15]
        corners_rel = corners - centers.repeat(1, 1, 3)

        spatial = self.spatial0(centers)
        structural_corner = self.face_rotate(corners_rel)
        normal_diff = _neighbor_normal_diff(normals, neighbors)
        structural_normal = self.normal_corr(normal_diff)
        structural = torch.cat([structural_corner, structural_normal, normals], dim=-1)
        structural = self.structural0(structural)

        combined1 = torch.cat([spatial, structural], dim=-1)
        spatial1 = self.combine1(combined1)
        if self.use_attention:
            agg1 = self.agg1(structural, neighbors)
        else:
            agg1 = _neighbor_max_aggregate(structural, neighbors)
        structural1 = self.agg1_mlp(agg1)

        combined2 = torch.cat([spatial1, structural1], dim=-1)
        spatial2 = self.combine2(combined2)
        if self.use_attention:
            agg2 = self.agg2(structural1, neighbors)
        else:
            agg2 = _neighbor_max_aggregate(structural1, neighbors)
        structural2 = self.agg2_mlp(agg2)

        fused = self.fusion(torch.cat([spatial2, structural2], dim=-1))
        concat_all = torch.cat([spatial1, spatial2, fused], dim=-1)
        fea = self.concat_mlp(concat_all)
        return fea.max(dim=1)[0]  # (B, 1024) mesh embedding


class MeshFaceNet(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.5, use_attention: bool = False):
        super().__init__()
        self.backbone = _MeshBackbone(use_attention=use_attention)
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, faces: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        embedding = self.backbone(faces, neighbors)
        return self.head(embedding)


class MeshGAT(MeshFaceNet):
    def __init__(self, n_classes: int, dropout: float = 0.5):
        super().__init__(n_classes, dropout, use_attention=True)


# ------------------------------------------------------------ VoxelCNN ---

class VoxelCNN(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1), nn.BatchNorm3d(64), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, voxels: torch.Tensor) -> torch.Tensor:
        # voxels: (B, D, H, W, 1) (channels-last, matching the Keras/NPZ layout) -> (B, 1, D, H, W)
        x = voxels.permute(0, 4, 1, 2, 3)
        x = self.conv(x)
        x = x.mean(dim=(2, 3, 4))  # global average pool
        return self.head(x)


# ---------------------------------------------------------------- MVCNN ---

class _MVBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return x.mean(dim=(2, 3))


class MVCNN(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.4):
        super().__init__()
        self.backbone = _MVBackbone()
        self.head = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        # views: (B, n_views, H, W, 1) -> per-view backbone, then max-pool across views
        b, v, h, w, c = views.shape
        x = views.permute(0, 1, 4, 2, 3).reshape(b * v, c, h, w)
        emb = self.backbone(x).reshape(b, v, -1)
        pooled = emb.max(dim=1)[0]
        return self.head(pooled)


# ------------------------------------------------------------ FusionNet ---

class TabularMLP(nn.Module):
    def __init__(self, n_features: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(n_features, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MeshFaceNetMV(nn.Module):
    """MeshFaceNet + a multiview (_MVBackbone, as used by MVCNN) branch -
    one controlled addition on top of the plain mesh-only architecture, to
    isolate whatever accuracy delta the rendered-view context adds on its
    own, rather than changing anything else about the mesh backbone/head."""

    def __init__(self, n_classes: int, dropout: float = 0.5, use_attention: bool = False):
        super().__init__()
        self.mesh_backbone = _MeshBackbone(use_attention=use_attention)
        self.mv_backbone = _MVBackbone()
        self.head = nn.Sequential(
            nn.Linear(1024 + 64, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, faces: torch.Tensor, neighbors: torch.Tensor, views: torch.Tensor) -> torch.Tensor:
        mesh_emb = self.mesh_backbone(faces, neighbors)
        b, v, h, w, c = views.shape
        mv_x = views.permute(0, 1, 4, 2, 3).reshape(b * v, c, h, w)
        mv_emb = self.mv_backbone(mv_x).reshape(b, v, -1).max(dim=1)[0]
        fused = torch.cat([mesh_emb, mv_emb], dim=-1)
        return self.head(fused)


class MeshGATMV(MeshFaceNetMV):
    def __init__(self, n_classes: int, dropout: float = 0.5):
        super().__init__(n_classes, dropout, use_attention=True)


class FusionNet(nn.Module):
    def __init__(self, n_features: int, n_classes: int, dropout: float = 0.4):
        super().__init__()
        self.mesh_backbone = _MeshBackbone(use_attention=False)
        self.tabular = TabularMLP(n_features)
        self.head = nn.Sequential(
            nn.Linear(1024 + 64, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, faces: torch.Tensor, neighbors: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        mesh_emb = self.mesh_backbone(faces, neighbors)
        tab_emb = self.tabular(tabular)
        fused = torch.cat([mesh_emb, tab_emb], dim=-1)
        return self.head(fused)


class FusionNetMV(nn.Module):
    """FusionNet (mesh + tabular) plus the same multiview branch added to
    MeshFaceNetMV/MeshGATMV - the three-way fusion variant."""

    def __init__(self, n_features: int, n_classes: int, dropout: float = 0.4):
        super().__init__()
        self.mesh_backbone = _MeshBackbone(use_attention=False)
        self.tabular = TabularMLP(n_features)
        self.mv_backbone = _MVBackbone()
        self.head = nn.Sequential(
            nn.Linear(1024 + 64 + 64, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, faces: torch.Tensor, neighbors: torch.Tensor, tabular: torch.Tensor, views: torch.Tensor) -> torch.Tensor:
        mesh_emb = self.mesh_backbone(faces, neighbors)
        tab_emb = self.tabular(tabular)
        b, v, h, w, c = views.shape
        mv_x = views.permute(0, 1, 4, 2, 3).reshape(b * v, c, h, w)
        mv_emb = self.mv_backbone(mv_x).reshape(b, v, -1).max(dim=1)[0]
        fused = torch.cat([mesh_emb, tab_emb, mv_emb], dim=-1)
        return self.head(fused)


# ----------------------------------------------------- MetricEmbeddingNet ---

class MetricEmbeddingNet(nn.Module):
    def __init__(self, embedding_dim: int = 64):
        super().__init__()
        self.backbone = _MeshBackbone(use_attention=False)
        self.projection = nn.Linear(1024, embedding_dim)

    def forward(self, faces: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        emb = self.backbone(faces, neighbors)
        emb = self.projection(emb)
        return F.normalize(emb, p=2, dim=-1)


# ------------------------------------------------------------ ContextGNN ---

class GraphAggregate(nn.Module):
    """Mean+max neighbor aggregation via scatter_reduce - the whole-dataset
    analogue of MeshGATAggregate/_neighbor_max_aggregate's mesh-face
    neighbor aggregation above, generalized from a fixed-3 face-adjacency to
    a variable-degree element-relationship graph (see
    scripts/build_relationship_graph.py: edges from real IFC relationships
    - ConnectedTo/a door's opening-fills-wall chain - plus spatial k-NN by
    element centroid). edge_index must already include a self-loop for
    every node (added in train_context_gnn.py) so a node with no real
    neighbor still aggregates a well-defined value (itself) rather than an
    empty reduction."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim * 3, out_dim)  # self + mean-neighbor + max-neighbor
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        n, d = x.shape
        gathered = x[src]
        idx = dst.unsqueeze(1).expand(-1, d)

        mean_agg = torch.zeros(n, d, device=x.device, dtype=x.dtype)
        mean_agg.scatter_reduce_(0, idx, gathered, reduce="mean", include_self=False)
        max_agg = torch.zeros(n, d, device=x.device, dtype=x.dtype)
        max_agg.scatter_reduce_(0, idx, gathered, reduce="amax", include_self=False)

        combined = torch.cat([x, mean_agg, max_agg], dim=1)
        return F.relu(self.bn(self.proj(combined)))


class ContextGNN(nn.Module):
    """Classifies each element using not just its own engineered tabular
    features, but its neighbors' features too - every other architecture in
    this file sees one element in total isolation. Node features are the
    same engineered tabular vector FusionNetMV's tabular branch uses;
    edges come from scripts/build_relationship_graph.py's one-time
    element-relationship graph (real IFC relationships + spatial k-NN,
    block-diagonal across source models - no edges between elements from
    different source files). Trained transductively, full-batch (the whole
    dataset's graph fits easily in GPU memory at this scale) - see
    train_context_gnn.py for the train/test masking."""

    def __init__(self, n_features: int, n_classes: int, dropout: float = 0.3, hidden: int = 128):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(n_features, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(dropout),
            nn.Linear(256, hidden), nn.ReLU(), nn.BatchNorm1d(hidden),
        )
        self.agg1 = GraphAggregate(hidden, hidden)
        self.agg2 = GraphAggregate(hidden, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        h = h + self.agg1(h, edge_index)
        h = h + self.agg2(h, edge_index)
        return self.head(h)
