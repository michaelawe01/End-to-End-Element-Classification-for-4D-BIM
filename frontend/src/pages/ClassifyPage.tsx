import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { ClassBreakdown, ClassBudget, ElementDetail, ElementMesh, ElementRow, ModelSummary } from "../types";
import FeaturePanel from "../components/FeaturePanel";
import ClassButtons from "../components/ClassButtons";
import ClassScopeSelector from "../components/ClassScopeSelector";
import ElementMeshViewer from "../components/ElementMeshViewer";
import IfcSceneViewer from "../components/IfcSceneViewer";
import { SELECTION_DRAG_MIME } from "../dnd";

interface Props {
  model: ModelSummary;
  targetClasses: string[];
  budgets: Record<string, ClassBudget>;
  onBudgetsChanged: (budgets: Record<string, ClassBudget>) => void;
  onModelRefresh: () => void;
}

function scopeKey(modelId: number, scope: string | null) {
  return `buvisdataextractor:cursor:${modelId}:${scope ?? "ALL"}`;
}

// A missing/deleted geometry file (manually removed from disk, or a
// collision-era cache entry invalidated for repair) comes back as an empty
// mesh rather than an error - surfaced explicitly here instead of silently
// rendering a blank 3D canvas with no explanation.
function hasMeshGeometry(mesh: ElementMesh): boolean {
  return (mesh.verts?.length ?? 0) > 0 && (mesh.faces?.length ?? 0) > 0;
}

export default function ClassifyPage({ model, targetClasses, budgets, onBudgetsChanged, onModelRefresh }: Props) {
  const [classes, setClasses] = useState<ClassBreakdown[]>([]);
  const [scope, setScope] = useState<string | null>(
    () => localStorage.getItem(`buvisdataextractor:scope:${model.id}`) || null
  );
  const [elements, setElements] = useState<ElementRow[]>([]);
  const [cursor, setCursor] = useState(0);
  // Set when the user clicks an element directly in the full-model viewer -
  // takes priority over the scoped cursor so you can classify whatever you
  // see, not just whatever the current scope/traversal position lands on.
  const [pickedGlobalId, setPickedGlobalId] = useState<string | null>(null);
  const [detail, setDetail] = useState<ElementDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedFlash, setSavedFlash] = useState(false);
  const [jumpInput, setJumpInput] = useState("");
  const [selection, setSelection] = useState<string[]>([]);
  const [batchBusy, setBatchBusy] = useState(false);
  // When true, clicking a category button merges the current selection's
  // geometry into one synthetic entity and classifies that instead of
  // batch-classifying each element individually (classifyBatch). Reset
  // whenever the selection is cleared/replaced, so it can't silently carry
  // over to an unrelated later selection.
  const [mergeMode, setMergeMode] = useState(false);
  const [bulkProgress, setBulkProgress] = useState<{ done: number; total: number; label: string } | null>(null);
  // Scope-independent GlobalId pool for box-select: the viewer always shows
  // the full model regardless of the current traversal scope filter, so
  // box-select candidates must too, rather than being silently constrained
  // to whatever ifc_class scope happens to be selected.
  const [allGlobalIds, setAllGlobalIds] = useState<string[]>([]);

  useEffect(() => {
    api.modelClasses(model.id).then(setClasses);
  }, [model.id]);

  useEffect(() => {
    setSelection([]);
    api.modelElements(model.id, {}).then((rows) => setAllGlobalIds(rows.map((r) => r.global_id)));
  }, [model.id]);

  // Exits merge-pending whenever the selection empties, regardless of which
  // of the several setSelection([]) call sites did it - cheaper and harder
  // to miss than threading a reset through every one of them individually.
  useEffect(() => {
    if (selection.length === 0) setMergeMode(false);
  }, [selection]);

  // Reload the element list whenever the model or the scope changes, and
  // restore whatever cursor position was last saved for this scope.
  useEffect(() => {
    let active = true;
    api.modelElements(model.id, { ifcClass: scope }).then((rows) => {
      if (!active) return;
      setElements(rows);
      const savedCursor = parseInt(localStorage.getItem(scopeKey(model.id, scope)) || "0", 10);
      setCursor(Number.isFinite(savedCursor) ? Math.min(Math.max(savedCursor, 0), Math.max(rows.length - 1, 0)) : 0);
    });
    return () => {
      active = false;
    };
  }, [model.id, scope]);

  useEffect(() => {
    localStorage.setItem(`buvisdataextractor:scope:${model.id}`, scope ?? "");
  }, [model.id, scope]);

  useEffect(() => {
    localStorage.setItem(scopeKey(model.id, scope), String(cursor));
  }, [model.id, scope, cursor]);

  const cursorRow = elements[cursor] ?? null;
  const currentGlobalId = pickedGlobalId ?? cursorRow?.global_id ?? null;

  useEffect(() => {
    if (!currentGlobalId) {
      setDetail(null);
      return;
    }
    setLoading(true);
    setError(null);
    api
      .elementDetail(model.id, currentGlobalId)
      .then(setDetail)
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false));
  }, [currentGlobalId, model.id]);

  const totalLabeled = useMemo(() => classes.reduce((s, c) => s + c.labeled, 0), [classes]);
  const totalElements = useMemo(() => classes.reduce((s, c) => s + c.total, 0), [classes]);

  function flashSaved() {
    setSavedFlash(true);
    setTimeout(() => setSavedFlash(false), 1200);
  }

  function findNextUnlabeled(fromIndex: number): number | null {
    for (let step = 1; step <= elements.length; step++) {
      const idx = (fromIndex + step) % elements.length;
      if (!elements[idx].label) return idx;
    }
    return null;
  }

  async function classify(label: string) {
    if (!currentGlobalId || batchBusy) return;
    setError(null);
    const wasUnlabeled = !detail?.label;
    const ifcClass = detail?.features.ifc_class as string | undefined;
    // Reuses the same busy flag the batch/merge/drag paths already guard
    // on (disables the class buttons via ClassButtons' disabled prop below)
    // - without this, clicking (or double-clicking) again before the first
    // request's response comes back could fire two classify calls for the
    // same element. Both would read it as "not yet labeled" and both
    // increment that class's budget counter, even though only one label
    // record survives - exactly the kind of drift reconcile() just fixed.
    setBatchBusy(true);
    try {
      const res = await api.classify(model.id, currentGlobalId, label);
      onBudgetsChanged(res.budgets);
      flashSaved();

      setElements((prev) => prev.map((e) => (e.global_id === currentGlobalId ? { ...e, label } : e)));
      setClasses((prev) =>
        prev.map((c) => (c.ifc_class === ifcClass ? { ...c, labeled: c.labeled + (wasUnlabeled ? 1 : 0) } : c))
      );
      onModelRefresh();

      if (pickedGlobalId) {
        // A viewer-click classification is a one-off - return to wherever
        // traversal was, rather than staying parked on the picked element.
        setPickedGlobalId(null);
      } else if (wasUnlabeled) {
        const next = findNextUnlabeled(cursor);
        if (next !== null) setCursor(next);
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setBatchBusy(false);
    }
  }

  // Shared sequential bulk-classify core used by both box-select batches and
  // drag-drop-a-whole-ifc-class drops. Sequential, not Promise.all: budget/
  // per-model-cap gating in db.can_classify depends on counts updated by the
  // previous call, so ordering matters for correctness - same reasoning as
  // single classify.
  async function classifyMany(targetIds: string[], label: string): Promise<{ successCount: number; skipped: string[] }> {
    let successCount = 0;
    const skipped: string[] = [];
    for (const gid of targetIds) {
      setBulkProgress({ done: successCount + skipped.length, total: targetIds.length, label });
      try {
        await api.classify(model.id, gid, label);
        successCount += 1;
        setElements((prev) => prev.map((e) => (e.global_id === gid ? { ...e, label } : e)));
      } catch (e) {
        skipped.push(`${gid}: ${String(e)}`);
      }
    }
    setBulkProgress(null);
    return { successCount, skipped };
  }

  async function classifyBatch(label: string) {
    if (selection.length === 0) return;
    setError(null);
    setBatchBusy(true);
    const targetIds = selection;
    try {
      const { successCount, skipped } = await classifyMany(targetIds, label);
      const status = await api.datasetStatus();
      onBudgetsChanged(status.budgets);
      flashSaved();
      setSelection([]);
      onModelRefresh();
      if (skipped.length > 0) {
        setError(
          `Classified ${successCount}/${targetIds.length} as ${label} - ${skipped.length} skipped. ` +
            `First skip reason: ${skipped[0]}`
        );
      }
    } finally {
      setBatchBusy(false);
    }
  }

  // Right-click "Merge selected" in the viewer: doesn't call the backend
  // yet (merging + classifying happens together, server-side, as one
  // POST /api/dataset/classify-merged call) - just arms mergeMode so the
  // next category button click commits the merge with that label, the same
  // way a plain selection arms classifyBatch.
  function handleMergeSelected(globalIds: string[]) {
    if (globalIds.length < 2) return;
    setSelection(globalIds);
    setPickedGlobalId(null);
    setMergeMode(true);
  }

  async function classifyMergedSelection(label: string) {
    if (selection.length < 2 || batchBusy) return;
    setError(null);
    if (!confirm(
      `Merge ${selection.length} selected elements into one combined entity and classify it as "${label}"?\n\n` +
        `The ${selection.length} source elements will be marked as consumed by this merge and can no longer ` +
        `be classified individually.`
    )) {
      return;
    }
    setBatchBusy(true);
    try {
      const res = await api.classifyMerged(model.id, selection, label);
      onBudgetsChanged(res.budgets);
      flashSaved();
      setSelection([]);
      setMergeMode(false);
      onModelRefresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBatchBusy(false);
    }
  }

  // Drag-drop a classification chip (e.g. "IfcBeam 0/5" from the scope
  // selector) onto a target category button: bulk-classify every element of
  // that native IFC class into the dropped-on label, in one action.
  async function classifyByIfcClass(ifcClass: string, label: string) {
    if (batchBusy) return;
    setError(null);
    let rows: ElementRow[];
    try {
      rows = await api.modelElements(model.id, { ifcClass });
    } catch (e) {
      setError(String(e));
      return;
    }
    if (rows.length === 0) {
      setError(`No ${ifcClass} elements in this model.`);
      return;
    }
    const alreadyDifferent = rows.filter((r) => r.label && r.label !== label).length;
    const confirmMsg =
      `Classify all ${rows.length} ${ifcClass} element${rows.length === 1 ? "" : "s"} as "${label}"?` +
      (alreadyDifferent > 0 ? `\n\n${alreadyDifferent} already have a different label and will be reassigned.` : "");
    if (!confirm(confirmMsg)) return;

    setBatchBusy(true);
    try {
      const targetIds = rows.map((r) => r.global_id);
      const { successCount, skipped } = await classifyMany(targetIds, label);
      const [status, refreshedClasses] = await Promise.all([api.datasetStatus(), api.modelClasses(model.id)]);
      onBudgetsChanged(status.budgets);
      setClasses(refreshedClasses);
      flashSaved();
      onModelRefresh();
      if (skipped.length > 0) {
        setError(
          `Classified ${successCount}/${targetIds.length} ${ifcClass} elements as ${label} - ${skipped.length} skipped. ` +
            `First skip reason: ${skipped[0]}`
        );
      }
    } finally {
      setBatchBusy(false);
    }
  }

  // Drag-drop the current multi-selection (shift-click, box-select, or
  // cross-select) onto a target category button: the drag-based counterpart
  // to clicking a category button with a selection active (classifyBatch) -
  // same effect, offered as a drag for symmetry with the classification-chip
  // and now dataset-wide class list this website manages.
  async function classifyDroppedSelection(ids: string[], label: string) {
    if (batchBusy || ids.length === 0) return;
    setError(null);
    if (!confirm(`Classify ${ids.length} selected element${ids.length === 1 ? "" : "s"} as "${label}"?`)) return;

    setBatchBusy(true);
    try {
      const { successCount, skipped } = await classifyMany(ids, label);
      const status = await api.datasetStatus();
      onBudgetsChanged(status.budgets);
      flashSaved();
      setSelection([]);
      onModelRefresh();
      if (skipped.length > 0) {
        setError(
          `Classified ${successCount}/${ids.length} as ${label} - ${skipped.length} skipped. ` +
            `First skip reason: ${skipped[0]}`
        );
      }
    } finally {
      setBatchBusy(false);
    }
  }

  function changeScope(nextScope: string | null) {
    // An explicit box-select otherwise shadows the scope's viewer highlight
    // (see viewerHighlightIds below) - clicking a classification chip should
    // always visibly take over, not silently no-op behind a stale selection.
    setSelection([]);
    setScope(nextScope);
  }

  function goPrev() {
    setPickedGlobalId(null);
    setCursor((c) => Math.max(c - 1, 0));
  }
  function goNext() {
    setPickedGlobalId(null);
    setCursor((c) => Math.min(c + 1, elements.length - 1));
  }
  function jumpNextUnlabeled() {
    setPickedGlobalId(null);
    const next = findNextUnlabeled(cursor);
    if (next !== null) setCursor(next);
  }
  function jumpToIndex(oneIndexed: number) {
    if (!Number.isFinite(oneIndexed)) return;
    const idx = Math.min(Math.max(Math.round(oneIndexed) - 1, 0), elements.length - 1);
    setPickedGlobalId(null);
    setCursor(idx);
  }

  if (elements.length === 0) {
    return (
      <div className="classify-page">
        <ClassScopeSelector
          classes={classes}
          totalElements={totalElements}
          totalLabeled={totalLabeled}
          scope={scope}
          onChange={changeScope}
        />
        <div className="empty-state">
          <h3>No elements in this scope.</h3>
        </div>
      </div>
    );
  }

  const displayIfcClass = (detail?.features.ifc_class as string | undefined) ?? cursorRow?.ifc_class;
  const displayName = (detail?.features.name as string | null | undefined) ?? cursorRow?.name;

  // What the viewer should highlight as a group: an explicit box-select
  // takes priority (it drives the batch-classify footer), otherwise - if a
  // classification chip is active - every element already loaded for that
  // scope (elements was fetched for exactly this scope above, so no extra
  // request is needed). "All" (scope === null) intentionally highlights
  // nothing here; that's the whole model, not "a classification".
  const viewerHighlightIds = selection.length > 0 ? selection : scope ? elements.map((e) => e.global_id) : [];

  return (
    <div className="classify-page">
      <ClassScopeSelector
        classes={classes}
        totalElements={totalElements}
        totalLabeled={totalLabeled}
        scope={scope}
        onChange={changeScope}
      />

      <div className="classify-topbar">
        <div className="topbar-identity">
          {selection.length > 0 ? (
            <span
              className={`selection-indicator${mergeMode ? " merge-pending" : ""}`}
              draggable={!mergeMode}
              onDragStart={(e) => {
                e.dataTransfer.setData(SELECTION_DRAG_MIME, JSON.stringify(selection));
                e.dataTransfer.effectAllowed = "copy";
              }}
              title={
                mergeMode
                  ? "Click a category below to merge these into one classified entity"
                  : "Drag onto a category below to classify all selected elements at once"
              }
            >
              {selection.length} element{selection.length === 1 ? "" : "s"} selected
              {mergeMode ? " (will be merged into one)" : ""}
            </span>
          ) : pickedGlobalId ? (
            <span className="picked-indicator">Picked from viewer</span>
          ) : (
            <span className="element-position">
              {cursor + 1} / {elements.length}
              {scope && <span className="element-scope"> in {scope}</span>}
            </span>
          )}
          {selection.length === 0 && !pickedGlobalId && (
            <span className="element-identity">
              {displayIfcClass && <span className="element-class">{displayIfcClass}</span>}
              {displayName && <span className="element-name">&ldquo;{displayName}&rdquo;</span>}
              {detail?.label && <span className="already-labeled">labeled: {detail.label}</span>}
              {detail?.merged_into && (
                <span className="merged-indicator" title={`Consumed by merge ${detail.merged_into}`}>
                  merged into another entity - can't classify individually
                </span>
              )}
            </span>
          )}
        </div>
        <div className="nav-buttons">
          {savedFlash && <span className="saved-flash">Saved ✓</span>}
          {mergeMode && (
            <button onClick={() => setMergeMode(false)}>Cancel merge</button>
          )}
          {selection.length > 0 && (
            <button onClick={() => setSelection([])}>Clear selection</button>
          )}
          {pickedGlobalId && (
            <button onClick={() => setPickedGlobalId(null)}>Back to traversal</button>
          )}
          <button onClick={goPrev} disabled={cursor === 0}>
            ← Prev
          </button>
          <button onClick={goNext} disabled={cursor >= elements.length - 1}>
            Next →
          </button>
          <button onClick={jumpNextUnlabeled}>Jump to next unlabeled</button>
          <form
            className="jump-to-form"
            onSubmit={(e) => {
              e.preventDefault();
              jumpToIndex(parseInt(jumpInput, 10));
              setJumpInput("");
            }}
          >
            <input
              type="number"
              min={1}
              max={elements.length}
              placeholder={`# (1-${elements.length})`}
              value={jumpInput}
              onChange={(e) => setJumpInput(e.target.value)}
            />
            <button type="submit">Go</button>
          </form>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="classify-grid">
        <div className="panel feature-col">
          {loading && <div className="loading">Loading features…</div>}
          {detail && <FeaturePanel features={detail.features} />}
        </div>

        <div className="panel viewer-col">
          <div className="viewer-label">Model viewer</div>
          <div className="viewer-box">
            <IfcSceneViewer
              modelId={model.id}
              highlightGlobalId={currentGlobalId}
              onPick={(gid, mode) => {
                if (mode === "add") {
                  // Ctrl/Cmd-click: build up the multi-selection one element
                  // at a time, same destination as box-/cross-select.
                  setPickedGlobalId(null);
                  setSelection((prev) => (prev.includes(gid) ? prev : [...prev, gid]));
                } else if (mode === "remove") {
                  // Shift-click: prune a specific element back out of an
                  // existing multi-selection.
                  setPickedGlobalId(null);
                  setSelection((prev) => prev.filter((id) => id !== gid));
                } else {
                  setSelection([]);
                  setPickedGlobalId(gid);
                }
              }}
              selectedGlobalIds={viewerHighlightIds}
              onBoxSelect={(ids) => {
                // A fresh box-/cross-select always starts a new selection,
                // distinct from ctrl/shift-click which edit the current one
                // - so it exits a pending merge rather than silently
                // retargeting it at a different set of elements.
                setMergeMode(false);
                setSelection(ids);
              }}
              candidateGlobalIds={allGlobalIds}
              onMergeSelected={handleMergeSelected}
            />
          </div>
        </div>

        <div className="panel viewer-col">
          <div className="viewer-label">Mesh</div>
          <div className="viewer-box">
            {detail && hasMeshGeometry(detail.mesh) && <ElementMeshViewer mesh={detail.mesh} />}
            {detail && !hasMeshGeometry(detail.mesh) && (
              <div className="viewer-load-error">
                No geometry available for this element (its stored or cached geometry file is missing).
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="classify-footer">
        {bulkProgress && (
          <div className="bulk-progress">
            Classifying {bulkProgress.label}: {bulkProgress.done}/{bulkProgress.total}…
          </div>
        )}
        <ClassButtons
          classes={targetClasses}
          budgets={budgets}
          currentModelId={model.id}
          selectedLabel={selection.length > 0 ? null : detail?.label ?? null}
          onClassify={mergeMode ? classifyMergedSelection : selection.length > 0 ? classifyBatch : classify}
          onDropIfcClass={classifyByIfcClass}
          onDropSelection={classifyDroppedSelection}
          disabled={batchBusy || (selection.length === 0 && Boolean(detail?.merged_into))}
        />
        {mergeMode && (
          <div className="footer-hint">
            Merge pending: click a category to combine the selected elements' geometry into one classified entity.
          </div>
        )}
      </div>
    </div>
  );
}
