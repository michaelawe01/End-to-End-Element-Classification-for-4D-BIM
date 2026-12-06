import { useEffect, useMemo, useState } from "react";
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

const DEFAULT_COLUMN_WIDTH = 44;
const MAX_CELL_CHARS = 15;
// Rendering every labeled element as a real <tr> with ~55 cells stops being
// usable well before a dataset this size (tens of thousands of rows = ~1M+
// DOM cells, enough to make the whole page hang). Paginate instead of
// virtualizing - simpler, and Prev/Next in the expanded mesh view still
// walks the full filtered set by advancing the page under the hood.
const PAGE_SIZE = 200;

// Deterministic 3-letter acronym from a snake_case key, e.g.
// "geom_vertex_count" -> "GVC", "qto_length" -> "QLE" (padded from the last
// word when there aren't 3 words to take initials from). Collisions between
// unrelated fields are possible but harmless - the full field name is
// always one hover away via the header's title attribute.
function acronym(key: string): string {
  const words = key.split("_").filter(Boolean);
  let out = words.map((w) => w[0]?.toUpperCase() ?? "").join("").slice(0, 3);
  const last = words[words.length - 1] ?? "";
  let i = 1;
  while (out.length < 3 && i < last.length) {
    out += last[i].toUpperCase();
    i++;
  }
  return out.padEnd(3, "X").slice(0, 3);
}

function humanize(key: string): string {
  return key.replace(/_/g, " ");
}

function truncate(value: string, max = MAX_CELL_CHARS): string {
  return value.length > max ? `${value.slice(0, max)}…` : value;
}

export default function ReviewPage({ models, classes: targetClasses, onChanged }: Props) {
  const [rows, setRows] = useState<LabelRecord[]>([]);
  const [modelFilter, setModelFilter] = useState<string>("");
  const [labelFilter, setLabelFilter] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [expandedKey, setExpandedKey] = useState<string | null>(null);
  const [expandedMesh, setExpandedMesh] = useState<ElementMesh | null>(null);
  const [expandError, setExpandError] = useState<string | null>(null);
  const [selectedKeys, setSelectedKeys] = useState<Set<string>>(new Set());
  const [bulkDeleting, setBulkDeleting] = useState(false);
  const [colWidths, setColWidths] = useState<Record<string, number>>({});
  const [resizing, setResizing] = useState<{ key: string; startX: number; startWidth: number } | null>(null);
  const [page, setPage] = useState(0);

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

  // Also re-fetch when the model library changes size (upload/delete from
  // the sidebar, which doesn't go through this page's own onChanged) - a
  // model deleted elsewhere cascades its labels server-side immediately,
  // but this page's row list otherwise wouldn't know to drop them until a
  // filter happened to change. models.length (not the array reference)
  // avoids re-fetching on every unrelated models update, e.g. the warm-
  // progress poll re-creating the array without actually adding/removing one.
  useEffect(refresh, [modelFilter, labelFilter, models.length]);

  // Filters changed out from under an open/selected row - drop stale state
  // rather than leaving a selection or an expanded panel pointing at a row
  // that's no longer in view.
  useEffect(() => {
    setSelectedKeys(new Set());
    setExpandedKey(null);
    setExpandedMesh(null);
    setExpandError(null);
    setPage(0);
  }, [modelFilter, labelFilter]);

  const pageCount = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const pagedRows = useMemo(
    () => rows.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE),
    [rows, page]
  );

  useEffect(() => {
    if (!resizing) return;
    const onMove = (e: MouseEvent) => {
      const delta = e.clientX - resizing.startX;
      setColWidths((prev) => ({ ...prev, [resizing.key]: Math.max(28, resizing.startWidth + delta) }));
    };
    const onUp = () => setResizing(null);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [resizing]);

  const labelCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    rows.forEach((r) => {
      counts[r.label] = (counts[r.label] ?? 0) + 1;
    });
    return counts;
  }, [rows]);

  async function loadMeshFor(row: LabelRecord) {
    setExpandedKey(row.key);
    setExpandedMesh(null);
    setExpandError(null);
    try {
      const mesh = await api.labelMesh(row.key);
      const hasGeometry = (mesh.verts?.length ?? 0) > 0 && (mesh.faces?.length ?? 0) > 0;
      if (!hasGeometry) {
        setExpandError(
          "No geometry stored for this element (it may have had no Representation at classify time, " +
            "or its source file/cache has since been removed)."
        );
        return;
      }
      setExpandedMesh(mesh);
    } catch (e) {
      setExpandError(String(e));
    }
  }

  function toggleExpand(row: LabelRecord) {
    if (expandedKey === row.key) {
      setExpandedKey(null);
      setExpandedMesh(null);
      setExpandError(null);
      return;
    }
    loadMeshFor(row);
  }

  function goExpandedRelative(delta: number) {
    if (!expandedKey) return;
    const idx = rows.findIndex((r) => r.key === expandedKey);
    if (idx === -1) return;
    const next = rows[idx + delta];
    if (!next) return;
    // The viewer is a fixed overlay now (not inline in the table - see the
    // lightbox below), so unlike before there's no table row it needs to be
    // positioned next to, and no need to touch `page` to make one visible:
    // traversal just walks the full filtered `rows` array directly,
    // independent of whichever page happens to be showing underneath.
    loadMeshFor(next);
  }

  function closeLightbox() {
    setExpandedKey(null);
    setExpandedMesh(null);
    setExpandError(null);
  }

  // Arrow keys drive the same traversal as the Prev/Next buttons while the
  // lightbox is open, so "keep clicking to go through all of them" doesn't
  // require re-aiming the mouse at a fixed button every time; Escape closes.
  useEffect(() => {
    if (!expandedKey) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeLightbox();
      else if (e.key === "ArrowLeft") goExpandedRelative(-1);
      else if (e.key === "ArrowRight") goExpandedRelative(1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [expandedKey, rows]);

  async function handleDelete(row: LabelRecord) {
    if (!confirm(`Remove classification "${row.label}" for ${row.ifc_class ?? ""} "${row.name ?? row.global_id}"?\n\nThis deletes its stored geometry and clears its label so it can be reclassified.`)) {
      return;
    }
    try {
      await api.deleteLabel(row.key);
      setRows((prev) => prev.filter((r) => r.key !== row.key));
      setSelectedKeys((prev) => {
        const next = new Set(prev);
        next.delete(row.key);
        return next;
      });
      if (expandedKey === row.key) {
        closeLightbox();
      }
      onChanged();
    } catch (e) {
      alert(String(e));
    }
  }

  // Delete the element currently shown in the lightbox, then keep the
  // lightbox open and jump straight to the next one, instead of closing -
  // this is for paging through and pruning misclassifications as you spot
  // them, without having to re-open the viewer after every delete.
  async function handleDeleteFromLightbox(row: LabelRecord) {
    if (!confirm(`Remove classification "${row.label}" for ${row.ifc_class ?? ""} "${row.name ?? row.global_id}"?\n\nThis deletes its stored geometry and clears its label so it can be reclassified.`)) {
      return;
    }
    const idx = rows.findIndex((r) => r.key === row.key);
    try {
      await api.deleteLabel(row.key);
      const remaining = rows.filter((r) => r.key !== row.key);
      setRows(remaining);
      setSelectedKeys((prev) => {
        const next = new Set(prev);
        next.delete(row.key);
        return next;
      });
      onChanged();
      if (remaining.length === 0) {
        closeLightbox();
      } else {
        loadMeshFor(remaining[Math.min(idx, remaining.length - 1)]);
      }
    } catch (e) {
      alert(String(e));
    }
  }

  function toggleSelected(key: string) {
    setSelectedKeys((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  function toggleSelectAll() {
    // Selects/deselects the current page only - selection itself persists
    // across page changes (it's not reset on page nav, only on a filter
    // change), so selecting across several pages before bulk-deleting still
    // works, it's just not a single "select all" click.
    const pageKeys = pagedRows.map((r) => r.key);
    const allSelected = pageKeys.length > 0 && pageKeys.every((k) => selectedKeys.has(k));
    setSelectedKeys((prev) => {
      const next = new Set(prev);
      if (allSelected) pageKeys.forEach((k) => next.delete(k));
      else pageKeys.forEach((k) => next.add(k));
      return next;
    });
  }

  async function handleBulkDelete() {
    const keys = Array.from(selectedKeys);
    if (keys.length === 0) return;
    if (!confirm(`Delete ${keys.length} selected classification${keys.length === 1 ? "" : "s"}? This also clears their labels so they can be reclassified.`)) {
      return;
    }
    setBulkDeleting(true);
    const failed: string[] = [];
    try {
      for (const key of keys) {
        try {
          await api.deleteLabel(key);
        } catch (e) {
          failed.push(`${key}: ${String(e)}`);
        }
      }
      setRows((prev) => prev.filter((r) => !selectedKeys.has(r.key) || failed.some((f) => f.startsWith(r.key))));
      setSelectedKeys(new Set());
      if (expandedKey && keys.includes(expandedKey)) {
        setExpandedKey(null);
        setExpandedMesh(null);
        setExpandError(null);
      }
      onChanged();
      if (failed.length > 0) {
        alert(`${keys.length - failed.length}/${keys.length} deleted. First failure: ${failed[0]}`);
      }
    } finally {
      setBulkDeleting(false);
    }
  }

  const expandedIndex = expandedKey ? rows.findIndex((r) => r.key === expandedKey) : -1;
  const expandedRow = expandedIndex >= 0 ? rows[expandedIndex] : null;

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
        {selectedKeys.size > 0 && (
          <button className="review-btn review-btn-danger" onClick={handleBulkDelete} disabled={bulkDeleting}>
            {bulkDeleting ? "Deleting…" : `Delete selected (${selectedKeys.size})`}
          </button>
        )}
        <div className="review-pager">
          <button className="review-btn" onClick={() => setPage((p) => Math.max(p - 1, 0))} disabled={page <= 0}>
            ← Page
          </button>
          <span>
            {page + 1} / {pageCount}
          </span>
          <button
            className="review-btn"
            onClick={() => setPage((p) => Math.min(p + 1, pageCount - 1))}
            disabled={page >= pageCount - 1}
          >
            Page →
          </button>
        </div>
        <div className="review-count">{loading ? "Loading…" : `${rows.length} classified elements`}</div>
      </div>

      <div className="review-table-wrap">
        <table className="review-table">
          <colgroup>
            <col style={{ width: 28 }} />
            <col style={{ width: 56 }} />
            <col style={{ width: 90 }} />
            <col style={{ width: 140 }} />
            <col style={{ width: 56 }} />
            <col style={{ width: 56 }} />
            {COLUMN_KEYS.map((k) => (
              <col key={k} style={{ width: colWidths[k] ?? DEFAULT_COLUMN_WIDTH }} />
            ))}
          </colgroup>
          <thead>
            <tr>
              <th>
                <input
                  type="checkbox"
                  checked={pagedRows.length > 0 && pagedRows.every((r) => selectedKeys.has(r.key))}
                  onChange={toggleSelectAll}
                  title="Select all on this page"
                />
              </th>
              <th>Mesh</th>
              <th>Label</th>
              <th>Model</th>
              <th>View</th>
              <th>Del</th>
              {COLUMN_KEYS.map((k) => (
                <th key={k} title={humanize(k)} className="review-th-resizable">
                  {acronym(k)}
                  <span
                    className="review-col-resizer"
                    onMouseDown={(e) => {
                      e.preventDefault();
                      setResizing({ key: k, startX: e.clientX, startWidth: colWidths[k] ?? DEFAULT_COLUMN_WIDTH });
                    }}
                  />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {pagedRows.map((row) => (
              <tr key={row.key} className={selectedKeys.has(row.key) ? "review-row-selected" : ""}>
                <td>
                  <input type="checkbox" checked={selectedKeys.has(row.key)} onChange={() => toggleSelected(row.key)} />
                </td>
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
                    Del
                  </button>
                </td>
                {COLUMN_KEYS.map((k) => {
                  const formatted = formatValue(row[k]);
                  return (
                    <td key={k} title={formatted}>
                      {truncate(formatted)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        {rows.length === 0 && !loading && <div className="empty-state">No classified elements match these filters yet.</div>}
      </div>

      {/* Fixed overlay, not inline in the table - stays in exactly the same
          screen position for every element, so Prev/Next (or the arrow
          keys) let you click straight through the whole filtered set
          without the viewer jumping around to wherever that row happens to
          be rendered. */}
      {expandedKey && (
        <div className="mesh-lightbox-overlay" onClick={closeLightbox}>
          <div className="mesh-lightbox" onClick={(e) => e.stopPropagation()}>
            <div className="mesh-lightbox-header">
              <div className="mesh-lightbox-info">
                <span className="review-detail-position">
                  {expandedIndex + 1} / {rows.length}
                </span>
                {expandedRow && (
                  <span className="mesh-lightbox-meta">
                    &middot; <strong>{expandedRow.label}</strong>
                    {expandedRow.ifc_class ? ` · ${expandedRow.ifc_class}` : ""}
                    {expandedRow.name ? ` · "${expandedRow.name}"` : ""}
                  </span>
                )}
              </div>
              <div className="mesh-lightbox-actions">
                {expandedRow && (
                  <button
                    className="review-btn review-btn-danger"
                    onClick={() => handleDeleteFromLightbox(expandedRow)}
                    title="Delete this classification"
                  >
                    Del
                  </button>
                )}
                <button className="review-btn" onClick={closeLightbox} title="Close (Esc)">
                  ✕ Close
                </button>
              </div>
            </div>
            <div className="mesh-lightbox-body">
              <button
                className="mesh-lightbox-arrow mesh-lightbox-arrow-left"
                onClick={() => goExpandedRelative(-1)}
                disabled={expandedIndex <= 0}
                title="Previous classified element (←)"
              >
                ←
              </button>
              <div className="review-detail-viewer">
                {expandError ? (
                  <div className="error-banner">{expandError}</div>
                ) : expandedMesh ? (
                  <ElementMeshViewer mesh={expandedMesh} />
                ) : (
                  <div className="loading">Loading mesh…</div>
                )}
              </div>
              <button
                className="mesh-lightbox-arrow mesh-lightbox-arrow-right"
                onClick={() => goExpandedRelative(1)}
                disabled={expandedIndex === -1 || expandedIndex >= rows.length - 1}
                title="Next classified element (→)"
              >
                →
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
