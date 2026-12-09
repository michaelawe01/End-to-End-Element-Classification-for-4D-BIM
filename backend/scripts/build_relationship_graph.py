"""Builds the element-relationship graph ContextGNN trains on: one global
graph, block-diagonal across all source IFC models (no edges between
elements from different source files), covering every element in the
canonical training pool (backend/data/dataset/training/tabular.parquet).

6 edge sources, unioned into one undirected adjacency:
  (a) Real IFC relationships - requires re-opening each source .ifc file
      once (these are live inverse-relationship attributes, not cached
      anywhere - see app/extraction/relationships.py, which only ever
      derived scalar counts from these, discarding the target identities).
      For each labeled element:
        - ConnectedTo / ConnectedFrom (IfcRelConnectsElements): direct
          element-to-element structural connections.
        - HasOpenings -> IfcOpeningElement -> HasFillings -> the element
          that fills it (e.g. a Wall's opening <-> the Door/Window filling
          it) - a two-hop traversal, since the opening itself is a
          separate (unlabeled) entity, not a target class in this dataset.
      Edges are kept only when BOTH endpoints are in the labeled training
      pool for the same source file.
  (b) IfcRelContainedInSpatialStructure (ContainsElements/RelatedElements/
      RelatingStructure): every pair of labeled elements that share the
      same immediate spatial container (e.g. the same storey) gets an
      edge - a coarser, container-level companion to the proximity edges
      below (2 elements can share a storey without being each other's
      nearest neighbors).
  (c) IfcRelAggregates (IsDecomposedBy/RelatedObjects/RelatingObject):
      decomposition siblings (e.g. an assembly's parts) get edges to each
      other, and to the assembly itself if the assembly is also a labeled
      element (not just a spatial-structure parent, which is already
      covered by (b)).
  (d) IfcRelAssociatesMaterial (HasAssociations/RelatedObjects/
      RelatingMaterial): every pair of labeled elements that share the
      same material assignment gets an edge - 2 elements made of the same
      material are a genuine (if soft) correlation signal this project's
      material_name/material_names columns already hint at as tabular
      features, now also expressed structurally.
  (e) IfcRelDefinesByProperties (IsDefinedBy/RelatedObjects/
      RelatingPropertyDefinition): every pair of labeled elements sharing
      the same property-set definition instance gets an edge - common in
      Revit-style exports where one Pset template is shared by every
      instance of a type, so this doubles as a soft same-type signal.
  (f) Spatial k-NN (k=8, consistent with this codebase's existing
      point-cloud k=16/20 precedents) by element centroid distance, within
      the same source model only - catches physically-adjacent elements
      with no explicitly modeled IFC relationship (common in practice).
      Centroids come from each element's already-cached mesh .npz
      (verts.mean(axis=0)) - no IFC re-opening needed for this part.

(b)-(e) can each produce a dense clique within one group (every labeled
element on the same storey, say) - at this dataset's scale (6{,}468
elements across 86 files, tens of elements per group typically) that's
still a modest edge count, not a scaling concern.

Writes backend/data/dataset/training/element_graph.json:
  {"edges": [[key_a, key_b], ...], "edge_source": {"<key_a>|<key_b>": "relation"|"proximity"|"both"}}
keyed by the canonical element `key` (source_filename__GlobalId), so
training/train_context_gnn.py can map to whatever node-index ordering it
chooses independent of this script's internals. "relation" now covers all
of (a)-(e) unioned - the edge_source distinction that matters downstream
is "did an explicit IFC/authoring-tool relationship produce this edge, or
only geometric proximity", not which of the 5 relationship types it was.

Run standalone (~87 IFC re-opens, a few minutes):
    venv\\Scripts\\python.exe scripts\\build_relationship_graph.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ifcopenshell
import numpy as np
import pandas as pd

from app import feature_cache  # noqa: E402
from app.config import DATASET_DIR, MODELS_DIR  # noqa: E402

TRAINING_DIR = DATASET_DIR / "training"
OUT_PATH = TRAINING_DIR / "element_graph.json"
K_NEIGHBORS = 8


def real_relationship_edges(ifc_file, keys_by_global_id: dict[str, str]) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()

    def add_edge(gid_a: str, gid_b: str):
        key_a, key_b = keys_by_global_id.get(gid_a), keys_by_global_id.get(gid_b)
        if key_a and key_b and key_a != key_b:
            edges.add(tuple(sorted((key_a, key_b))))

    for gid, key in keys_by_global_id.items():
        try:
            el = ifc_file.by_guid(gid)
        except Exception:
            continue

        try:
            for rel in getattr(el, "ConnectedTo", ()) or ():
                other = getattr(rel, "RelatedElement", None)
                if other is not None:
                    add_edge(gid, other.GlobalId)
        except Exception:
            pass

        try:
            for rel in getattr(el, "ConnectedFrom", ()) or ():
                other = getattr(rel, "RelatingElement", None)
                if other is not None:
                    add_edge(gid, other.GlobalId)
        except Exception:
            pass

        try:
            for void_rel in getattr(el, "HasOpenings", ()) or ():
                opening = getattr(void_rel, "RelatedOpeningElement", None)
                if opening is None:
                    continue
                for fill_rel in getattr(opening, "HasFillings", ()) or ():
                    filler = getattr(fill_rel, "RelatedBuildingElement", None)
                    if filler is not None:
                        add_edge(gid, filler.GlobalId)
        except Exception:
            pass

    return edges


# (ifc_class, relating_attr, related_attr) for the 4 "shared-grouping-object"
# relationship types - every pair of labeled elements that share the same
# relating object (same storey / same aggregation parent / same material /
# same property-set definition) gets an edge. Keyed on the relating
# object's STEP line id (entity.id()), not its GlobalId, since
# IfcMaterial/IfcPropertySet don't have GlobalIds - this still correctly
# unions multiple relationship instances that point at the identical
# relating entity (some authoring tools emit one rel per element even when
# they share a single material/Pset).
GROUPING_REL_DEFS = [
    ("IfcRelContainedInSpatialStructure", "RelatingStructure", "RelatedElements"),
    ("IfcRelAggregates", "RelatingObject", "RelatedObjects"),
    ("IfcRelAssociatesMaterial", "RelatingMaterial", "RelatedObjects"),
    ("IfcRelDefinesByProperties", "RelatingPropertyDefinition", "RelatedObjects"),
]


def grouping_relationship_edges(ifc_file, keys_by_global_id: dict[str, str]) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    for ifc_class, relating_attr, related_attr in GROUPING_REL_DEFS:
        groups: dict[int, set[str]] = {}
        try:
            rels = ifc_file.by_type(ifc_class)
        except Exception:
            continue
        for rel in rels:
            relating = getattr(rel, relating_attr, None)
            if relating is None:
                continue
            group_key = relating.id()
            members = groups.setdefault(group_key, set())
            # IfcRelAggregates: the relating object itself may also be a
            # labeled element (an assembly decomposed into parts) - (b)
            # (IfcRelContainedInSpatialStructure) already covers the
            # spatial-structure case, this adds the element-to-element one.
            relating_gid = getattr(relating, "GlobalId", None)
            relating_key = keys_by_global_id.get(relating_gid) if relating_gid else None
            if relating_key:
                members.add(relating_key)
            for obj in getattr(rel, related_attr, ()) or ():
                gid = getattr(obj, "GlobalId", None)
                key = keys_by_global_id.get(gid) if gid else None
                if key:
                    members.add(key)
        for members in groups.values():
            members = sorted(members)
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    edges.add((members[i], members[j]))
    return edges


def spatial_knn_edges(keys: list[str], centroids: np.ndarray, k: int) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    n = len(keys)
    if n < 2:
        return edges
    k = min(k, n - 1)
    for i in range(n):
        dists = np.linalg.norm(centroids - centroids[i], axis=1)
        dists[i] = np.inf
        nearest = np.argpartition(dists, k)[:k]
        for j in nearest:
            edges.add(tuple(sorted((keys[i], keys[int(j)]))))
    return edges


def main():
    df = pd.read_parquet(TRAINING_DIR / "tabular.parquet")
    print(f"{len(df)} labeled elements across {df['source_filename'].nunique()} source models.")

    all_edges: dict[tuple[str, str], set[str]] = {}

    def record(edges: set[tuple[str, str]], source: str):
        for e in edges:
            all_edges.setdefault(e, set()).add(source)

    for source_filename, group in df.groupby("source_filename"):
        keys = group["key"].tolist()
        global_ids = group["global_id"].tolist()
        model_ids = group["model_id"].tolist()
        keys_by_global_id = dict(zip(global_ids, keys))

        # (a)-(e) real/grouping relationships - re-open this source file once
        ifc_path = MODELS_DIR / source_filename
        if ifc_path.exists():
            try:
                ifc_file = ifcopenshell.open(str(ifc_path))
                rel_edges = real_relationship_edges(ifc_file, keys_by_global_id)
                group_edges = grouping_relationship_edges(ifc_file, keys_by_global_id)
                rel_edges |= group_edges
                record(rel_edges, "relation")
            except Exception as e:
                print(f"  {source_filename}: failed to open/parse ({e}), skipping relationship edges")
                rel_edges = set()
        else:
            print(f"  {source_filename}: not found on disk, skipping relationship edges")
            rel_edges = set()

        # (f) spatial k-NN - from cached centroids. feature_cache (keyed by
        # model_id + global_id, actively maintained - see app/feature_cache.py)
        # is used instead of labels.jsonl's geometry_npz_path field, which
        # for a meaningful fraction of older label records points at a
        # legacy/stale filename convention that was never retroactively
        # migrated (confirmed directly: only ~43% of this training set's
        # geometry_npz_path values resolve to a file that still exists,
        # vs. ~91% via feature_cache for the same elements).
        centroids = []
        valid_keys = []
        for key, gid, model_id in zip(keys, global_ids, model_ids):
            try:
                cached = feature_cache.get(int(model_id), gid)
                verts = (cached or {}).get("geometry_arrays", {}).get("verts")
                if verts is not None and len(verts) > 0:
                    centroids.append(np.mean(np.asarray(verts, dtype=np.float64), axis=0))
                    valid_keys.append(key)
            except Exception:
                continue
        if len(valid_keys) >= 2:
            knn_edges = spatial_knn_edges(valid_keys, np.array(centroids), K_NEIGHBORS)
            record(knn_edges, "proximity")

        print(f"  {source_filename}: {len(keys)} elements, {len(rel_edges)} relation edges, "
              f"{len(valid_keys)} with usable geometry for k-NN")

    edge_list = [list(e) for e in all_edges.keys()]
    edge_source = {f"{a}|{b}": ("both" if len(srcs) > 1 else next(iter(srcs))) for (a, b), srcs in all_edges.items()}

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"edges": edge_list, "edge_source": edge_source}), encoding="utf-8")
    print(f"\nWrote {len(edge_list)} edges -> {OUT_PATH}")
    n_relation = sum(1 for s in edge_source.values() if s in ("relation", "both"))
    n_proximity = sum(1 for s in edge_source.values() if s in ("proximity", "both"))
    print(f"  from real relationships: {n_relation}, from spatial k-NN: {n_proximity}")


if __name__ == "__main__":
    main()
