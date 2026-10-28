import { Fragment, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { ElementMesh, LabelRecord, ModelSummary } from "../types";
import { GROUPS, formatValue } from "../components/FeaturePanel";
import MeshThumbnail from "../components/MeshThumbnail";
import ElementMeshViewer from "../components/ElementMeshViewer";

interface Props {
  models: ModelSummary[];
  classes: string[];
  onChanged: () => void;
}

// Flattened, in the same order as the per-element FeaturePanel groups, minus
// psets_json (too large for a table cell - still visible via "Details").
const COLUMN_KEYS = GROUPS.flatMap((g) => g.keys).filter((k) => k !== "psets_json");

export default function ReviewPage({ models, classes: targetClasses, onChanged }: Props) {
  const [rows, setRows] = useState<LabelRecord[]>([]);
  const [modelFilter, setModelFilter] = useState<string>("");
  const [labelFilter, setLabelFilter] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [expandedKey, setExpandedKey] = useState<string | null>(null);
  const [expandedMesh, setExpandedMesh] = useState<ElementMesh | null>(null);
  const [expandError, setExpandError] = useState<string | null>(null);

  const refresh = () => {
    setLoading(true);
    api
      .listLabels({
        modelId: modelFilter ? parseInt(modelFilter, 10) : undefined,
        label: labelFilter || undefined,
      })
      .then(setRows)
      .finally(() => setLoading(false));
  };

  useEffect(refresh, [modelFilter, labelFilter]);

  const labelCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    rows.forEach((r) => {
      counts[r.label] = (counts[r.label] ?? 0) + 1;
    });
    return counts;
  }, [rows]);

  async function toggleExpand(row: LabelRecord) {
    if (expandedKey === row.key) {
      setExpandedKey(null);
      setExpandedMesh(null);
      setExpandError(null);
      return;
    }
    setExpandedKey(row.key);
    setExpandedMesh(null);
    setExpandError(null);
    try {
      const mesh = await api.labelMesh(row.key);
      const hasGeometry = (mesh.verts?.length ?? 0) > 0 && (mesh.faces?.length ?? 0) > 0;
      if (!hasGeometry) {
        setExpandError("No geometry stored for this element (it may have had no Representation at classify time).");
        return;
      }
      setExpandedMesh(mesh);
    } catch (e) {
      setExpandError(String(e));
    }
  }

  async function handleDelete(row: LabelRecord) {
    if (!confirm(`Remove classification "${row.label}" for ${row.ifc_class ?? ""} "${row.name ?? row.global_id}"?\n\nThis deletes its stored geometry and clears its label so it can be reclassified.`)) {
      return;
    }
    try {
      await api.deleteLabel(row.key);
      setRows((prev) => prev.filter((r) => r.key !== row.key));
      if (expandedKey === row.key) {
        setExpandedKey(null);
        setExpandedMesh(null);
        setExpandError(null);
      }
      onChanged();
    } catch (e) {
      alert(String(e));
    }
  }

  return (
    <div className="review-page">
      <div className="review-toolbar">
        <select value={modelFilter} onChange={(e) => setModelFilter(e.target.value)}>
          <option value="">All models</option>
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.original_name}
            </option>
          ))}
        </select>
        <select value={labelFilter} onChange={(e) => setLabelFilter(e.target.value)}>
          <option value="">All classes</option>
          {targetClasses.map((c) => (
            <option key={c} value={c}>
              {c} {labelCounts[c] ? `(${labelCounts[c]})` : ""}
            </option>
          ))}
        </select>
        <div className="review-count">{loading ? "Loading…" : `${rows.length} classified elements`}</div>
      </div>

      <div className="review-table-wrap">
        <table className="review-table">
          <thead>
            <tr>
              <th>Mesh</th>
              <th>Label</th>
              <th>Model</th>
              <th>Details</th>
              <th>Delete</th>
              {COLUMN_KEYS.map((k) => (
                <th key={k}>{k.replace(/_/g, " ")}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <Fragment key={row.key}>
                <tr>
                  <td>
                    <MeshThumbnail labelKey={row.key} />
                  </td>
                  <td className="review-label-cell">{row.label}</td>
                  <td className="review-model-cell">{row.model_original_name ?? row.source_filename}</td>
                  <td>
                    <button className="review-btn" onClick={() => toggleExpand(row)}>
                      {expandedKey === row.key ? "Hide" : "View"}
                    </button>
                  </td>
                  <td>
                    <button className="review-btn review-btn-danger" onClick={() => handleDelete(row)}>
                      Delete
                    </button>
                  </td>
                  {COLUMN_KEYS.map((k) => (
                    <td key={k}>{formatValue(row[k])}</td>
                  ))}
                </tr>
                {expandedKey === row.key && (
                  <tr className="review-detail-row">
                    <td colSpan={COLUMN_KEYS.length + 5}>
                      <div className="review-detail">
                        <div className="review-detail-viewer">
                          {expandError ? (
                            <div className="error-banner">{expandError}</div>
                          ) : expandedMesh ? (
                            <ElementMeshViewer mesh={expandedMesh} />
                          ) : (
                            <div className="loading">Loading mesh…</div>
                          )}
                        </div>
                      </div>
                    </td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
        {rows.length === 0 && !loading && <div className="empty-state">No classified elements match these filters yet.</div>}
      </div>
    </div>
  );
}
