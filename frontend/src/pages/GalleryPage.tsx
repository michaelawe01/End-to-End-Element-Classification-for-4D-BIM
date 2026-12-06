import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { api } from "../api";
import type { ElementMesh, LabelRecord, ModelSummary } from "../types";
import MeshThumbnail, { type ThumbBackground } from "../components/MeshThumbnail";
import ElementMeshViewer from "../components/ElementMeshViewer";

interface Props {
  models: ModelSummary[];
  classes: string[];
}

// Rendered once per mesh and reused regardless of grid density - the tile's
// on-screen size is purely a CSS/layout concern (see --gallery-tile-min),
// not a reason to re-rasterize.
const RENDER_SIZE = 320;

type Density = "small" | "medium" | "large";
const TILE_MIN_PX: Record<Density, number> = { small: 140, medium: 200, large: 280 };

function shuffled<T>(items: T[]): T[] {
  const out = items.slice();
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

export default function GalleryPage({ models, classes: targetClasses }: Props) {
  const [rows, setRows] = useState<LabelRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [selectedClasses, setSelectedClasses] = useState<Set<string>>(new Set());
  const classesInitRef = useRef(false);
  const [count, setCount] = useState(24);
  const [density, setDensity] = useState<Density>("medium");
  const [background, setBackground] = useState<ThumbBackground>("dark");
  const [shuffleNonce, setShuffleNonce] = useState(0);

  const [openIndex, setOpenIndex] = useState<number | null>(null);
  const [openMesh, setOpenMesh] = useState<ElementMesh | null>(null);
  const [openError, setOpenError] = useState<string | null>(null);

  const refresh = () => {
    setLoading(true);
    api.listLabels({}).then(setRows).finally(() => setLoading(false));
  };

  // Same reasoning as ReviewPage: re-fetch when the model library changes
  // size, since a model deleted elsewhere cascades its labels server-side.
  useEffect(refresh, [models.length]);

  // Default to "every class" the first time the target-class list actually
  // arrives (it loads async in App.tsx), without stomping on a selection
  // the user has already made - including deliberately clearing it to none.
  useEffect(() => {
    if (!classesInitRef.current && targetClasses.length > 0) {
      setSelectedClasses(new Set(targetClasses));
      classesInitRef.current = true;
    }
  }, [targetClasses]);

  const labelCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    rows.forEach((r) => {
      counts[r.label] = (counts[r.label] ?? 0) + 1;
    });
    return counts;
  }, [rows]);

  const filteredRows = useMemo(
    () => rows.filter((r) => selectedClasses.has(r.label)),
    [rows, selectedClasses]
  );

  // Re-shuffles whenever the filter or the requested count changes, and also
  // on an explicit Shuffle click (shuffleNonce) even if neither did -
  // that's the "specific meshes are chosen at random" behavior.
  const sample = useMemo(
    () => shuffled(filteredRows).slice(0, count),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [filteredRows, count, shuffleNonce]
  );

  useEffect(() => {
    setOpenIndex(null);
    setOpenMesh(null);
    setOpenError(null);
  }, [sample]);

  function toggleClass(name: string) {
    setSelectedClasses((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  }

  async function openAt(index: number) {
    setOpenIndex(index);
    setOpenMesh(null);
    setOpenError(null);
    const row = sample[index];
    if (!row) return;
    try {
      const mesh = await api.labelMesh(row.key);
      const hasGeometry = (mesh.verts?.length ?? 0) > 0 && (mesh.faces?.length ?? 0) > 0;
      if (!hasGeometry) {
        setOpenError("No geometry stored for this element.");
        return;
      }
      setOpenMesh(mesh);
    } catch (e) {
      setOpenError(String(e));
    }
  }

  function closeLightbox() {
    setOpenIndex(null);
    setOpenMesh(null);
    setOpenError(null);
  }

  function goRelative(delta: number) {
    if (openIndex === null) return;
    const next = openIndex + delta;
    if (next < 0 || next >= sample.length) return;
    openAt(next);
  }

  useEffect(() => {
    if (openIndex === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeLightbox();
      else if (e.key === "ArrowLeft") goRelative(-1);
      else if (e.key === "ArrowRight") goRelative(1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openIndex, sample]);

  const openRow = openIndex !== null ? sample[openIndex] : null;

  return (
    <div className="gallery-page">
      <div className="gallery-class-row">
        <button className="review-btn" onClick={() => setSelectedClasses(new Set(targetClasses))}>
          All classes
        </button>
        <button className="review-btn" onClick={() => setSelectedClasses(new Set())}>
          None
        </button>
        {targetClasses.map((c) => (
          <button
            key={c}
            className={`scope-chip${selectedClasses.has(c) ? " selected" : ""}`}
            onClick={() => toggleClass(c)}
          >
            {c} <span className="scope-count">{labelCounts[c] ?? 0}</span>
          </button>
        ))}
      </div>

      <div className="gallery-toolbar">
        <label className="gallery-toolbar-group">
          Show
          <input
            type="number"
            min={1}
            max={200}
            value={count}
            onChange={(e) => setCount(Math.max(1, Math.min(200, parseInt(e.target.value, 10) || 1)))}
          />
          meshes
        </label>

        <label className="gallery-toolbar-group">
          Density
          <select value={density} onChange={(e) => setDensity(e.target.value as Density)}>
            <option value="small">Small (more per row)</option>
            <option value="medium">Medium</option>
            <option value="large">Large (fewer per row)</option>
          </select>
        </label>

        <div className="gallery-toolbar-group">
          Background
          <div className="segmented-toggle">
            <button
              className={background === "dark" ? "active" : ""}
              onClick={() => setBackground("dark")}
            >
              Dark
            </button>
            <button
              className={background === "light" ? "active" : ""}
              onClick={() => setBackground("light")}
            >
              Light
            </button>
          </div>
        </div>

        <button className="review-btn" onClick={() => setShuffleNonce((n) => n + 1)}>
          🔀 Shuffle
        </button>

        <div className="gallery-count">
          {loading
            ? "Loading…"
            : `Showing ${sample.length} of ${filteredRows.length} matching (${rows.length} classified total)`}
        </div>
      </div>

      <div className="gallery-scroll" style={{ "--gallery-tile-min": `${TILE_MIN_PX[density]}px` } as CSSProperties}>
        {sample.length === 0 && !loading && (
          <div className="empty-state">
            {selectedClasses.size === 0
              ? "Pick at least one class above to see meshes."
              : "No classified elements match the selected classes yet."}
          </div>
        )}
        <div className="gallery-grid">
          {sample.map((row, i) => (
            <div key={row.key} className="gallery-tile" onClick={() => openAt(i)} title="Click to inspect">
              <div className="gallery-tile-image" data-bg={background}>
                <MeshThumbnail labelKey={row.key} size={RENDER_SIZE} background={background} fill />
              </div>
              <div className="gallery-tile-caption">
                <span className="gallery-tile-label">{row.label}</span>
                <span className="gallery-tile-sub">
                  {row.ifc_class ?? ""}
                  {row.name ? ` · ${row.name}` : ""}
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>

      {openIndex !== null && (
        <div className="mesh-lightbox-overlay" onClick={closeLightbox}>
          <div className="mesh-lightbox" onClick={(e) => e.stopPropagation()}>
            <div className="mesh-lightbox-header">
              <div className="mesh-lightbox-info">
                <span className="review-detail-position">
                  {openIndex + 1} / {sample.length}
                </span>
                {openRow && (
                  <span className="mesh-lightbox-meta">
                    &middot; <strong>{openRow.label}</strong>
                    {openRow.ifc_class ? ` · ${openRow.ifc_class}` : ""}
                    {openRow.name ? ` · "${openRow.name}"` : ""}
                  </span>
                )}
              </div>
              <div className="mesh-lightbox-actions">
                <button className="review-btn" onClick={closeLightbox} title="Close (Esc)">
                  ✕ Close
                </button>
              </div>
            </div>
            <div className="mesh-lightbox-body">
              <button
                className="mesh-lightbox-arrow mesh-lightbox-arrow-left"
                onClick={() => goRelative(-1)}
                disabled={openIndex <= 0}
                title="Previous (←)"
              >
                ←
              </button>
              <div className="review-detail-viewer">
                {openError ? (
                  <div className="error-banner">{openError}</div>
                ) : openMesh ? (
                  <ElementMeshViewer mesh={openMesh} />
                ) : (
                  <div className="loading">Loading mesh…</div>
                )}
              </div>
              <button
                className="mesh-lightbox-arrow mesh-lightbox-arrow-right"
                onClick={() => goRelative(1)}
                disabled={openIndex >= sample.length - 1}
                title="Next (→)"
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
