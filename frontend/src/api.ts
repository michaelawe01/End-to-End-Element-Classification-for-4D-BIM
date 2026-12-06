import type {
  ClassBreakdown,
  DatasetStatus,
  ElementDetail,
  ElementMesh,
  ElementRow,
  LabelRecord,
  ModelSummary,
} from "./types";

const BASE = "http://localhost:8001";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, options);
  if (!res.ok) {
    const body = await res.text();
    let message = body;
    try {
      message = JSON.parse(body).detail ?? body;
    } catch {
      /* not json */
    }
    throw new Error(message || `Request failed: ${res.status}`);
  }
  return res.json();
}

export type BatchUploadResult = ModelSummary | { filename: string; error: string };

export const api = {
  uploadModel(file: File): Promise<ModelSummary> {
    const form = new FormData();
    form.append("file", file);
    return request(`/api/models/upload`, { method: "POST", body: form });
  },

  uploadModelsBatch(files: File[]): Promise<BatchUploadResult[]> {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    return request(`/api/models/upload-batch`, { method: "POST", body: form });
  },

  listModels(): Promise<ModelSummary[]> {
    return request(`/api/models`);
  },

  deleteModel(modelId: number, force = false): Promise<{ ok: boolean; deleted_labels: number; budgets: DatasetStatus["budgets"] }> {
    return request(`/api/models/${modelId}?force=${force}`, { method: "DELETE" });
  },

  modelSummary(modelId: number): Promise<ModelSummary> {
    return request(`/api/models/${modelId}/summary`);
  },

  modelFileUrl(modelId: number): string {
    return `${BASE}/api/models/${modelId}/file`;
  },

  modelElements(
    modelId: number,
    opts: { unlabeledOnly?: boolean; ifcClass?: string | null } = {}
  ): Promise<ElementRow[]> {
    const params = new URLSearchParams();
    if (opts.unlabeledOnly) params.set("unlabeled_only", "true");
    if (opts.ifcClass) params.set("ifc_class", opts.ifcClass);
    return request(`/api/models/${modelId}/elements?${params.toString()}`);
  },

  modelClasses(modelId: number): Promise<ClassBreakdown[]> {
    return request(`/api/models/${modelId}/classes`);
  },

  elementDetail(modelId: number, globalId: string): Promise<ElementDetail> {
    return request(
      `/api/models/${modelId}/elements/${encodeURIComponent(globalId)}`
    );
  },

  datasetClasses(): Promise<{ classes: string[]; min_models_per_class: number }> {
    return request(`/api/dataset/classes`);
  },

  addClass(name: string): Promise<{ classes: string[]; budgets: DatasetStatus["budgets"] }> {
    return request(`/api/dataset/classes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
  },

  deleteClass(name: string, force = false): Promise<{ classes: string[]; budgets: DatasetStatus["budgets"] }> {
    return request(`/api/dataset/classes/${encodeURIComponent(name)}?force=${force}`, { method: "DELETE" });
  },

  configureDataset(targetPerClass: number): Promise<DatasetStatus["budgets"]> {
    return request(`/api/dataset/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_per_class: targetPerClass }),
    });
  },

  datasetStatus(): Promise<DatasetStatus> {
    return request(`/api/dataset/status`);
  },

  getSettings(): Promise<{ enforce_model_diversity: boolean; min_models_per_class: number }> {
    return request(`/api/dataset/settings`);
  },

  updateSettings(enforceModelDiversity: boolean): Promise<{ enforce_model_diversity: boolean; budgets: DatasetStatus["budgets"] }> {
    return request(`/api/dataset/settings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enforce_model_diversity: enforceModelDiversity }),
    });
  },

  // Recomputes every class's current_count/distinct_models directly from
  // the actual label records, correcting any drift the incremental
  // per-classify counter picked up (e.g. from a double-submitted request).
  reconcile(): Promise<{ counts: Record<string, number>; budgets: DatasetStatus["budgets"] }> {
    return request(`/api/dataset/reconcile`, { method: "POST" });
  },

  classify(
    modelId: number,
    globalId: string,
    label: string
  ): Promise<{ ok: boolean; budgets: DatasetStatus["budgets"] }> {
    return request(`/api/dataset/classify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, global_id: globalId, label }),
    });
  },

  classifyMerged(
    modelId: number,
    globalIds: string[],
    label: string
  ): Promise<{ ok: boolean; merged_key: string; budgets: DatasetStatus["budgets"] }> {
    return request(`/api/dataset/classify-merged`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, global_ids: globalIds, label }),
    });
  },

  exportDataset(): Promise<{ rows: number; path: string | null; latest_path?: string }> {
    return request(`/api/dataset/export`, { method: "POST" });
  },

  listLabels(filters: { modelId?: number; label?: string; ifcClass?: string } = {}): Promise<LabelRecord[]> {
    const params = new URLSearchParams();
    if (filters.modelId !== undefined) params.set("model_id", String(filters.modelId));
    if (filters.label) params.set("label", filters.label);
    if (filters.ifcClass) params.set("ifc_class", filters.ifcClass);
    return request(`/api/dataset/labels?${params.toString()}`);
  },

  labelMesh(key: string): Promise<ElementMesh> {
    return request(`/api/dataset/labels/${encodeURIComponent(key)}/mesh`);
  },

  deleteLabel(key: string): Promise<{ ok: boolean; budgets: DatasetStatus["budgets"] }> {
    return request(`/api/dataset/labels/${encodeURIComponent(key)}`, { method: "DELETE" });
  },
};
