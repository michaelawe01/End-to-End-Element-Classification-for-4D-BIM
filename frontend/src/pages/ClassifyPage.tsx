import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { ClassBreakdown, ClassBudget, ElementDetail, ElementRow, ModelSummary } from "../types";
import FeaturePanel from "../components/FeaturePanel";
import ClassButtons from "../components/ClassButtons";
import ClassScopeSelector from "../components/ClassScopeSelector";
import ElementMeshViewer from "../components/ElementMeshViewer";
import IfcSceneViewer from "../components/IfcSceneViewer";

interface Props {
  model: ModelSummary;
  targetClasses: string[];
  budgets: Record<string, ClassBudget>;
  onBudgetsChanged: (budgets: Record<string, ClassBudget>) => void;
  onModelRefresh: () => void;
}

function scopeKey(modelId: number, scope: string | null) {
  return `buvisdata:cursor:${modelId}:${scope ?? "ALL"}`;
}

export default function ClassifyPage({ model, targetClasses, budgets, onBudgetsChanged, onModelRefresh }: Props) {
  const [classes, setClasses] = useState<ClassBreakdown[]>([]);
  const [scope, setScope] = useState<string | null>(
    () => localStorage.getItem(`buvisdata:scope:${model.id}`) || null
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

  useEffect(() => {
    api.modelClasses(model.id).then(setClasses);
  }, [model.id]);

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
    localStorage.setItem(`buvisdata:scope:${model.id}`, scope ?? "");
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
    if (!currentGlobalId) return;
    setError(null);
    const wasUnlabeled = !detail?.label;
    const ifcClass = detail?.features.ifc_class as string | undefined;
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
    }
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
          onChange={setScope}
        />
        <div className="empty-state">
          <h3>No elements in this scope.</h3>
        </div>
      </div>
    );
  }

  const displayIfcClass = (detail?.features.ifc_class as string | undefined) ?? cursorRow?.ifc_class;
  const displayName = (detail?.features.name as string | null | undefined) ?? cursorRow?.name;

  return (
    <div className="classify-page">
      <ClassScopeSelector
        classes={classes}
        totalElements={totalElements}
        totalLabeled={totalLabeled}
        scope={scope}
        onChange={setScope}
      />

      <div className="classify-topbar">
        <div>
          {pickedGlobalId ? (
            <span className="picked-indicator">Picked from viewer</span>
          ) : (
            <>
              Element {cursor + 1} / {elements.length}
              {scope ? ` in ${scope}` : ""}
            </>
          )}
          {" "}&middot; {displayIfcClass} {displayName ? `"${displayName}"` : ""}
          {detail?.label && <span className="already-labeled"> &middot; labeled: {detail.label}</span>}
        </div>
        <div className="nav-buttons">
          {savedFlash && <span className="saved-flash">Saved ✓</span>}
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
          <div className="viewer-label">
            Element viewer (full model, highlighted) &middot; click an element to select it
          </div>
          <div className="viewer-box">
            <IfcSceneViewer modelId={model.id} highlightGlobalId={currentGlobalId} onPick={setPickedGlobalId} />
          </div>
        </div>

        <div className="panel viewer-col">
          <div className="viewer-label">Element mesh viewer (extracted geometry)</div>
          <div className="viewer-box">
            {detail && <ElementMeshViewer mesh={detail.mesh} />}
          </div>
        </div>
      </div>

      <div className="classify-footer">
        <ClassButtons
          classes={targetClasses}
          budgets={budgets}
          currentModelId={model.id}
          selectedLabel={detail?.label ?? null}
          onClassify={classify}
        />
      </div>
    </div>
  );
}
