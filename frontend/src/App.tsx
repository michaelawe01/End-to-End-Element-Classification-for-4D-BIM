import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { ClassBudget, ModelSummary } from "./types";
import ClassifyPage from "./pages/ClassifyPage";
import ReviewPage from "./pages/ReviewPage";
import GalleryPage from "./pages/GalleryPage";
import HelpModal from "./components/HelpModal";
import "./App.css";

const MAX_BATCH_UPLOAD = 10;

export default function App() {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [targetClasses, setTargetClasses] = useState<string[]>([]);
  const [page, setPage] = useState<"classify" | "review" | "gallery">("classify");
  const [activeModelId, setActiveModelId] = useState<number | null>(() => {
    const saved = localStorage.getItem("buvisdataextractor:activeModelId");
    return saved ? parseInt(saved, 10) : null;
  });
  const [budgets, setBudgets] = useState<Record<string, ClassBudget>>({});
  const [targetInput, setTargetInput] = useState<string>(
    () => localStorage.getItem("buvisdataextractor:targetInput") || "100"
  );
  const [newClassName, setNewClassName] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadErrors, setUploadErrors] = useState<string[]>([]);
  const [exportMsg, setExportMsg] = useState<string | null>(null);
  const [enforceModelDiversity, setEnforceModelDiversity] = useState(true);
  const [minModelsPerClass, setMinModelsPerClass] = useState(5);
  const [theme, setTheme] = useState<"dark" | "light">(
    () => (localStorage.getItem("buvisdataextractor:theme") as "dark" | "light" | null) ?? "light"
  );
  const [helpOpen, setHelpOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("buvisdataextractor:theme", theme);
  }, [theme]);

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

  // A model warms its geometry cache lazily - only once something actually
  // opens it (see backend/app/session.py), not eagerly for every upload -
  // so most models in a large library will never become geometry_warm until
  // viewed, and "not warm yet" is their normal resting state, not a
  // transient one. Polling on that would mean polling forever. Poll only
  // while a warm pass is actually, currently running (bounded: it always
  // finishes and flips geometry_warming back off).
  useEffect(() => {
    if (models.length === 0 || !models.some((m) => m.geometry_warming)) return;
    const t = setTimeout(refreshModels, 1000);
    return () => clearTimeout(t);
  }, [models]);

  useEffect(() => {
    localStorage.setItem("buvisdataextractor:targetInput", targetInput);
  }, [targetInput]);

  useEffect(() => {
    if (activeModelId !== null) {
      localStorage.setItem("buvisdataextractor:activeModelId", String(activeModelId));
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

  async function handleReconcile() {
    const res = await api.reconcile();
    setBudgets(res.budgets);
    const total = Object.values(res.counts).reduce((s, n) => s + n, 0);
    setExportMsg(`Reconciled class counts against ${total} actual labeled elements.`);
  }

  async function handleModelRefresh() {
    const summary = await api.modelSummary(activeModelId!);
    setModels((prev) => prev.map((m) => (m.id === summary.id ? summary : m)));
  }

  function handleReviewChanged() {
    refreshStatus();
    refreshModels();
  }

  async function handleAddClass() {
    const name = newClassName.trim();
    if (!name) return;
    try {
      const res = await api.addClass(name);
      setTargetClasses(res.classes);
      setBudgets(res.budgets);
      setNewClassName("");
    } catch (err) {
      alert(String(err));
    }
  }

  async function handleDeleteClass(name: string) {
    if (!confirm(`Delete class "${name}"?`)) return;
    try {
      const res = await api.deleteClass(name, false);
      setTargetClasses(res.classes);
      setBudgets(res.budgets);
    } catch (err) {
      const message = String(err);
      if (message.includes("labeled element")) {
        if (!confirm(`${message}\n\nDelete anyway?`)) return;
        try {
          const res = await api.deleteClass(name, true);
          setTargetClasses(res.classes);
          setBudgets(res.budgets);
        } catch (err2) {
          alert(String(err2));
        }
        return;
      }
      alert(message);
    }
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <h1>BuvisDataExtractor</h1>
        <nav className="page-tabs">
          <button className={page === "classify" ? "active" : ""} onClick={() => setPage("classify")}>
            Classify
          </button>
          <button className={page === "review" ? "active" : ""} onClick={() => setPage("review")}>
            Review classified
          </button>
          <button className={page === "gallery" ? "active" : ""} onClick={() => setPage("gallery")}>
            Mesh gallery
          </button>
        </nav>
        <div className="header-controls">
          <label>
            Class target:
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
                ? `Diversity enforced: a class can only fill up to target once contributions are spread across >= ${minModelsPerClass} models`
                : "Diversity off: any single model may supply an entire class's full target"
            }
          >
            <input
              type="checkbox"
              checked={enforceModelDiversity}
              onChange={(e) => handleToggleDiversity(e.target.checked)}
            />
            Diversity
          </label>
          <button
            onClick={handleReconcile}
            title="Recompute class counts from the actual labeled elements - fixes drift if a budget number ever looks off"
          >
            Reconcile
          </button>
          <button onClick={handleExport} title="Export the labeled dataset as Parquet + NPZ">
            Export
          </button>
          <button className="help-button" onClick={() => setHelpOpen(true)} title="Guide">
            ?
          </button>
          <div className="segmented-toggle" title="Switch the whole app's color theme">
            <button className={theme === "dark" ? "active" : ""} onClick={() => setTheme("dark")}>
              Dark
            </button>
            <button className={theme === "light" ? "active" : ""} onClick={() => setTheme("light")}>
              Light
            </button>
          </div>
        </div>
      </header>
      {helpOpen && <HelpModal onClose={() => setHelpOpen(false)} />}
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
            {uploading && <div>Parsing model(s)…</div>}
          </div>

          <div className="class-budget-list">
            <h4>Class budgets</h4>
            <form
              className="add-class-form"
              onSubmit={(e) => {
                e.preventDefault();
                handleAddClass();
              }}
            >
              <input
                type="text"
                placeholder="New class name"
                value={newClassName}
                onChange={(e) => setNewClassName(e.target.value)}
              />
              <button type="submit">Add class</button>
            </form>
            {Object.values(budgets)
              .sort((a, b) => a.class_name.localeCompare(b.class_name))
              .map((b) => {
                const pct =
                  !b.ungated && b.target_count > 0
                    ? Math.min(100, Math.round((b.current_count / b.target_count) * 100))
                    : null;
                return (
                  <div key={b.class_name} className="budget-row">
                    <div className="budget-row-main">
                      <div className="budget-row-top">
                        <span className="budget-name">{b.class_name}</span>
                        <span className="budget-count">
                          {b.ungated ? `${b.current_count} (unlimited)` : `${b.current_count}/${b.target_count || "?"}`}
                        </span>
                      </div>
                      {pct !== null && (
                        <div className="budget-progress-track">
                          <div className="budget-progress-fill" style={{ width: `${pct}%` }} />
                        </div>
                      )}
                      {!b.ungated && (
                        <span className="budget-models">
                          {b.distinct_models} model{b.distinct_models === 1 ? "" : "s"}
                        </span>
                      )}
                    </div>
                    <button
                      className="class-delete-btn"
                      title="Delete class"
                      onClick={() => handleDeleteClass(b.class_name)}
                    >
                      ✕
                    </button>
                  </div>
                );
              })}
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
                    {m.geometry_warming && (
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

          {page === "gallery" && <GalleryPage models={models} classes={targetClasses} />}

          {page === "classify" && !activeModel && (
            <div className="empty-state">
              <h3>Upload an IFC model to get started.</h3>
              <p>Set a target-per-class count above before classifying, so dataset balancing kicks in from the start.</p>
            </div>
          )}

          {page === "classify" && activeModel && (
            <>
              <div className="model-summary">
                <span className="model-summary-name">{activeModel.original_name}</span>
                <span className="model-summary-count">{activeModel.element_count} elements</span>
                <div className="model-summary-classes">
                  {Object.entries(activeModel.unique_classes)
                    .sort((a, b) => b[1] - a[1])
                    .map(([k, v]) => (
                      <span key={k} className="model-summary-chip" title={k}>
                        {k.replace(/^Ifc/, "")}
                        <span className="model-summary-chip-count">{v}</span>
                      </span>
                    ))}
                </div>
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
