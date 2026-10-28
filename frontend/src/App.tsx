import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { ClassBudget, ModelSummary } from "./types";
import ClassifyPage from "./pages/ClassifyPage";
import ReviewPage from "./pages/ReviewPage";
import "./App.css";

const MAX_BATCH_UPLOAD = 10;

export default function App() {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [targetClasses, setTargetClasses] = useState<string[]>([]);
  const [page, setPage] = useState<"classify" | "review">("classify");
  const [activeModelId, setActiveModelId] = useState<number | null>(() => {
    const saved = localStorage.getItem("buvisdata:activeModelId");
    return saved ? parseInt(saved, 10) : null;
  });
  const [budgets, setBudgets] = useState<Record<string, ClassBudget>>({});
  const [targetInput, setTargetInput] = useState<string>(
    () => localStorage.getItem("buvisdata:targetInput") || "100"
  );
  const [uploading, setUploading] = useState(false);
  const [uploadErrors, setUploadErrors] = useState<string[]>([]);
  const [exportMsg, setExportMsg] = useState<string | null>(null);
  const [enforceModelDiversity, setEnforceModelDiversity] = useState(true);
  const [minModelsPerClass, setMinModelsPerClass] = useState(5);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const refreshStatus = () => api.datasetStatus().then((s) => setBudgets(s.budgets));
  const refreshModels = () => api.listModels().then(setModels);

  useEffect(() => {
    refreshStatus();
    refreshModels();
    api.datasetClasses().then((d) => setTargetClasses(d.classes));
    api.getSettings().then((s) => {
      setEnforceModelDiversity(s.enforce_model_diversity);
      setMinModelsPerClass(s.min_models_per_class);
    });
  }, []);

  // Several uploaded models warm their geometry cache in the background
  // (see backend/app/session.py) so uploads return instantly; poll while any
  // model is still warming so the sidebar indicator clears on its own.
  useEffect(() => {
    if (models.length === 0 || models.every((m) => m.geometry_warm)) return;
    const t = setTimeout(refreshModels, 1000);
    return () => clearTimeout(t);
  }, [models]);

  useEffect(() => {
    localStorage.setItem("buvisdata:targetInput", targetInput);
  }, [targetInput]);

  useEffect(() => {
    if (activeModelId !== null) {
      localStorage.setItem("buvisdata:activeModelId", String(activeModelId));
    }
  }, [activeModelId]);

  const activeModel = models.find((m) => m.id === activeModelId) ?? null;
  const targetConfigured = Object.values(budgets).some((b) => b.target_count > 0);

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const files = Array.from(e.target.files ?? []);
    if (files.length === 0) return;
    if (files.length > MAX_BATCH_UPLOAD) {
      alert(`Pick at most ${MAX_BATCH_UPLOAD} files at once.`);
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }
    setUploading(true);
    setUploadErrors([]);
    try {
      const results = await api.uploadModelsBatch(files);
      await refreshModels();
      const errors = results.filter((r): r is { filename: string; error: string } => "error" in r);
      const successes = results.filter((r): r is ModelSummary => "id" in r);
      setUploadErrors(errors.map((e) => `${e.filename}: ${e.error}`));
      if (successes.length > 0) setActiveModelId(successes[0].id);
    } catch (err) {
      alert(String(err));
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleDeleteModel(m: ModelSummary) {
    if (!confirm(`Delete "${m.original_name}" (${m.element_count} elements)?`)) return;
    try {
      await api.deleteModel(m.id, false);
    } catch (err) {
      const message = String(err);
      if (message.includes("classified element")) {
        if (!confirm(`${message}\n\nDelete anyway?`)) return;
        try {
          await api.deleteModel(m.id, true);
        } catch (err2) {
          alert(String(err2));
          return;
        }
      } else {
        alert(message);
        return;
      }
    }
    if (activeModelId === m.id) setActiveModelId(null);
    await refreshModels();
    refreshStatus();
  }

  async function handleSetTarget() {
    const n = parseInt(targetInput, 10);
    if (!Number.isFinite(n) || n <= 0) {
      alert("Enter a positive integer target per class.");
      return;
    }
    const b = await api.configureDataset(n);
    setBudgets(b);
  }

  async function handleToggleDiversity(checked: boolean) {
    setEnforceModelDiversity(checked);
    const res = await api.updateSettings(checked);
    setBudgets(res.budgets);
  }

  async function handleExport() {
    const res = await api.exportDataset();
    setExportMsg(res.rows > 0 ? `Exported ${res.rows} rows -> ${res.path}` : "No labeled elements yet.");
  }

  async function handleModelRefresh() {
    const summary = await api.modelSummary(activeModelId!);
    setModels((prev) => prev.map((m) => (m.id === summary.id ? summary : m)));
  }

  function handleReviewChanged() {
    refreshStatus();
    refreshModels();
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <h1>buvisdata</h1>
        <nav className="page-tabs">
          <button className={page === "classify" ? "active" : ""} onClick={() => setPage("classify")}>
            Classify
          </button>
          <button className={page === "review" ? "active" : ""} onClick={() => setPage("review")}>
            Review classified
          </button>
        </nav>
        <div className="header-controls">
          <label>
            Target per class:
            <input
              type="number"
              min={1}
              value={targetInput}
              onChange={(e) => setTargetInput(e.target.value)}
            />
          </label>
          <button onClick={handleSetTarget}>{targetConfigured ? "Update target" : "Set target"}</button>
          <label
            className="diversity-toggle"
            title={
              enforceModelDiversity
                ? `A class can only fill up to target once contributions are spread across >= ${minModelsPerClass} models`
                : "Any single model may supply an entire class's full target"
            }
          >
            <input
              type="checkbox"
              checked={enforceModelDiversity}
              onChange={(e) => handleToggleDiversity(e.target.checked)}
            />
            Require &ge;{minModelsPerClass} models per class
          </label>
          <button onClick={handleExport}>Export dataset (Parquet + NPZ)</button>
        </div>
      </header>
      {exportMsg && <div className="export-banner">{exportMsg}</div>}
      {uploadErrors.length > 0 && (
        <div className="error-banner">
          {uploadErrors.map((e, i) => (
            <div key={i}>{e}</div>
          ))}
        </div>
      )}

      <div className="app-body">
        <aside className="sidebar">
          <div className="upload-box">
            <input
              ref={fileInputRef}
              type="file"
              accept=".ifc,.ifcxml,.ifczip"
              multiple
              onChange={handleUpload}
              disabled={uploading}
            />
            <div className="upload-hint">Up to {MAX_BATCH_UPLOAD} files at once</div>
            {uploading && <div>Parsing model(s)…</div>}
          </div>

          <div className="class-budget-list">
            <h4>Class budgets</h4>
            {Object.values(budgets)
              .sort((a, b) => a.class_name.localeCompare(b.class_name))
              .map((b) => (
                <div key={b.class_name} className="budget-row">
                  <span>{b.class_name}</span>
                  <span>
                    {b.ungated ? `${b.current_count} (unlimited)` : `${b.current_count}/${b.target_count || "?"} (${b.distinct_models} models)`}
                  </span>
                </div>
              ))}
          </div>

          <div className="model-list">
            <h4>Models</h4>
            {models.map((m) => {
              const pct = m.geometry_warm_total > 0 ? Math.round((m.geometry_warm_progress / m.geometry_warm_total) * 100) : null;
              return (
                <div key={m.id} className={`model-item${m.id === activeModelId ? " active" : ""}`}>
                  <button className="model-item-main" onClick={() => setActiveModelId(m.id)}>
                    <div className="model-name">{m.original_name}</div>
                    <div className="model-meta">
                      {m.element_count} elements &middot; {m.labeled_count} labeled
                    </div>
                    {!m.geometry_warm && (
                      <div className="warm-progress" title="Pre-computing geometry in the background">
                        <div className="warm-progress-track">
                          <div
                            className="warm-progress-fill"
                            style={{ width: `${pct ?? 5}%` }}
                          />
                        </div>
                        <span className="warm-progress-label">
                          {pct !== null
                            ? `Parsing geometry… ${m.geometry_warm_progress}/${m.geometry_warm_total} (${pct}%)`
                            : "Parsing geometry…"}
                        </span>
                      </div>
                    )}
                  </button>
                  <button
                    className="model-delete-btn"
                    title="Delete model"
                    onClick={() => handleDeleteModel(m)}
                  >
                    ✕
                  </button>
                </div>
              );
            })}
          </div>
        </aside>

        <main className="main-area">
          {page === "review" && (
            <ReviewPage models={models} classes={targetClasses} onChanged={handleReviewChanged} />
          )}

          {page === "classify" && !activeModel && (
            <div className="empty-state">
              <h3>Upload an IFC model to get started.</h3>
              <p>Set a target-per-class count above before classifying, so dataset balancing kicks in from the start.</p>
            </div>
          )}

          {page === "classify" && activeModel && (
            <>
              <div className="model-summary">
                <strong>{activeModel.original_name}</strong> &middot; {activeModel.element_count} elements &middot;{" "}
                {Object.entries(activeModel.unique_classes)
                  .map(([k, v]) => `${k}:${v}`)
                  .join(", ")}
              </div>
              <ClassifyPage
                model={activeModel}
                targetClasses={targetClasses}
                budgets={budgets}
                onBudgetsChanged={setBudgets}
                onModelRefresh={handleModelRefresh}
              />
            </>
          )}
        </main>
      </div>
    </div>
  );
}
