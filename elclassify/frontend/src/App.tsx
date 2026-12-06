import { useEffect, useMemo, useState } from "react";
import IfcViewer from "./components/IfcViewer";
import { api, type JobStatus, type ModelSpec, type PredictResponse } from "./api";

function formatDuration(seconds: number): string {
  if (seconds < 1) return `${Math.round(seconds * 1000)}ms`;
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return `${m}m ${s}s`;
}

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [classes, setClasses] = useState<string[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [serverStatus, setServerStatus] = useState<string>("connecting…");

  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Cached full predict() result for the current (file, model) pair - a
  // class button click reuses this instead of re-running the model, so
  // only the FIRST class clicked after an upload/model-change pays the
  // cost of actually classifying every element.
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [activeClass, setActiveClass] = useState<string | null>(null);
  const [pickedGlobalId, setPickedGlobalId] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      // Independent calls, independent failure handling - one endpoint
      // being briefly unreachable (e.g. mid-restart) shouldn't also blank
      // out the other's already-successful result.
      const [modelsResult, classesResult] = await Promise.allSettled([api.listModels(), api.listClasses()]);
      const failures: string[] = [];

      if (modelsResult.status === "fulfilled") {
        setModels(modelsResult.value);
        setSelectedModel(modelsResult.value[0]?.name ?? "");
      } else {
        failures.push(`models (${modelsResult.reason})`);
      }

      if (classesResult.status === "fulfilled") {
        setClasses(classesResult.value);
      } else {
        failures.push(`classes (${classesResult.reason})`);
      }

      if (failures.length) {
        setError(`Failed to load ${failures.join(" and ")}. Is the Elclassify server running on port 8010?`);
        setServerStatus("not connected");
      } else {
        setServerStatus(`connected · ${modelsResult.status === "fulfilled" ? modelsResult.value.length : 0} models available`);
      }
    })();
  }, []);

  const selectedSpec = models.find((m) => m.name === selectedModel);

  const highlightGlobalIds = useMemo(() => {
    if (!result || !activeClass) return [];
    const key = activeClass === "(unclassified)" ? null : activeClass;
    return result.predictions
      .filter((p) => p.predicted_class === key)
      .map((p) => p.global_id);
  }, [result, activeClass]);

  function resetForNewSelection() {
    setResult(null);
    setActiveClass(null);
    setPickedGlobalId(null);
    setError(null);
    setProgress(null);
  }

  async function handleClassClick(cls: string) {
    if (!file || !selectedModel) return;

    // Toggle off if the same class is clicked again.
    if (activeClass === cls) {
      setActiveClass(null);
      return;
    }

    if (result) {
      // Already classified this (file, model) pair - just switch which
      // class is highlighted, instantly, no network call.
      setActiveClass(cls);
      return;
    }

    setLoading(true);
    setError(null);
    setProgress(null);
    try {
      const res = await api.predict(file, selectedModel, setProgress);
      setResult(res);
      setActiveClass(cls);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  const pickedPrediction = pickedGlobalId
    ? result?.predictions.find((p) => p.global_id === pickedGlobalId)
    : undefined;

  const allClassLabels = classes; // one button per class the models were trained on - always shown, regardless of whether a prediction has run yet
  const canClassify = !!file && !!selectedModel;

  return (
    <div style={{ display: "flex", height: "100%" }}>
      <aside
        style={{
          width: 340, flexShrink: 0, padding: "20px 18px", overflowY: "auto",
          borderRight: "1px solid #dbdbdb", display: "flex", flexDirection: "column", gap: 18,
        }}
      >
        <div>
          <h1 style={{ fontSize: 16, margin: "0 0 4px" }}>Elclassify</h1>
          <p style={{ fontSize: 11, color: "#525252", margin: 0, lineHeight: 1.5 }}>
            Standalone IFC element classifier - independent of buvisdata's labeling tool.
          </p>
          <div style={{ fontSize: 9, color: "#7f7f7f", marginTop: 6 }}>{serverStatus}</div>
        </div>

        <Section title="1. Upload an IFC file">
          <input
            type="file"
            accept=".ifc"
            onChange={(e) => {
              setFile(e.target.files?.[0] ?? null);
              resetForNewSelection();
            }}
            style={{ fontSize: 11, color: "#202020", width: "100%" }}
          />
        </Section>

        <Section title="2. Choose a model">
          <select
            value={selectedModel}
            onChange={(e) => {
              setSelectedModel(e.target.value);
              resetForNewSelection(); // a different model needs its own fresh classification
            }}
            style={selectStyle}
          >
            {models.map((m) => (
              <option key={m.name} value={m.name}>
                {m.display_name} — {(m.test_accuracy * 100).toFixed(1)}%
              </option>
            ))}
          </select>
          {selectedSpec && (
            <div style={{ fontSize: 9, color: "#7f7f7f", marginTop: 6, lineHeight: 1.5 }}>
              {selectedSpec.family.replace(/_/g, " ")} · needs {selectedSpec.input_type.replace(/_/g, " + ")} features
            </div>
          )}
        </Section>

        <Section title="3. Click a class to highlight it">
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {allClassLabels.map((cls) => (
              <ClassButton
                key={cls}
                label={cls}
                count={result ? result.counts_by_class[cls] ?? 0 : null}
                maxCount={result ? Math.max(...Object.values(result.counts_by_class), 1) : 1}
                active={activeClass === cls}
                busy={loading && activeClass === null}
                disabled={!canClassify || loading}
                onClick={() => handleClassClick(cls)}
              />
            ))}
          </div>
          {loading && (
            <div style={{ marginTop: 10 }}>
              <div style={{ height: 6, borderRadius: 3, background: "#e6e6e6", overflow: "hidden" }}>
                <div
                  style={{
                    height: "100%", borderRadius: 3, background: "#3568d4",
                    width: `${progress?.progress ?? 0}%`, transition: "width 0.3s ease",
                  }}
                />
              </div>
              <div style={{ fontSize: 10, color: "#525252", marginTop: 6 }}>
                {progress
                  ? `${progress.progress}% — ${progress.processed}/${progress.total} elements · ${formatDuration(progress.elapsed_seconds)} elapsed`
                  : "Starting…"}
              </div>
              <div style={{ fontSize: 9, color: "#7f7f7f", marginTop: 2 }}>
                Classifying every element with {selectedSpec?.display_name ?? selectedModel}. Every other class button will be instant after this.
              </div>
            </div>
          )}
          {result && !loading && (
            <div style={{ fontSize: 10, color: "#525252", marginTop: 8 }}>
              {activeClass
                ? `Highlighting ${highlightGlobalIds.length} element(s) predicted as "${activeClass}".`
                : `${result.total_count} elements classified with ${result.model} in ${formatDuration(result.elapsed_seconds)}${result.unclassified_count ? ` (${result.unclassified_count} had no usable geometry)` : ""}. Click a class above to highlight it.`}
            </div>
          )}
          {error && <div style={{ fontSize: 10, color: "#c23b3b", marginTop: 8 }}>{error}</div>}
        </Section>

        {pickedPrediction && (
          <Section title="Picked element">
            <div style={{ fontSize: 10, lineHeight: 1.6 }}>
              <div><b>{pickedPrediction.name || "(unnamed)"}</b></div>
              <div style={{ color: "#525252" }}>{pickedPrediction.ifc_class}</div>
              <div style={{ marginTop: 4 }}>
                predicted: <b>{pickedPrediction.predicted_class ?? "—"}</b>
                {pickedPrediction.confidence != null && (
                  <span style={{ color: "#525252" }}> ({(pickedPrediction.confidence * 100).toFixed(0)}%)</span>
                )}
              </div>
            </div>
          </Section>
        )}
      </aside>

      <main style={{ flex: 1, position: "relative" }}>
        {file ? (
          <IfcViewer file={file} highlightGlobalIds={highlightGlobalIds} onPick={setPickedGlobalId} />
        ) : (
          <div style={{ display: "flex", alignItems: "center", justifyContent: "center", height: "100%", color: "#7f7f7f" }}>
            Upload an IFC file to see it here.
          </div>
        )}
      </main>
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div>
      <h2 style={{ fontSize: 11, margin: "0 0 8px", color: "#202020" }}>{title}</h2>
      {children}
    </div>
  );
}

function ClassButton({
  label, count, maxCount, active, busy, disabled, onClick,
}: {
  label: string; count: number | null; maxCount: number; active: boolean;
  busy: boolean; disabled: boolean; onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      style={{
        display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10,
        padding: "7px 9px", borderRadius: 8, border: active ? "1px solid #3568d4" : "1px solid #dbdbdb",
        background: active ? "#3568d4" : "#f7f7f7", color: active ? "#fff" : "#202020",
        fontSize: 11, textAlign: "left", opacity: disabled ? 0.4 : 1,
      }}
    >
      <span>{label}</span>
      <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
        {count !== null && (
          <span
            style={{
              width: 36, height: 4, borderRadius: 2,
              background: active ? "#fff" : "#3568d4",
              opacity: Math.max(0.2, count / maxCount),
            }}
          />
        )}
        <b style={{ fontVariantNumeric: "tabular-nums" }}>{busy ? "…" : count === null ? "" : count}</b>
      </span>
    </button>
  );
}

const selectStyle: React.CSSProperties = {
  width: "100%", fontSize: 11, padding: "7px 9px", borderRadius: 8,
  border: "1px solid #dbdbdb", background: "#f7f7f7", color: "#202020",
};
