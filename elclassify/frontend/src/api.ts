// Elclassify's own API server, port 8010 - independent of buvisdata's
// backend (8001). Change this if you run the server on a different host.
const BASE_URL = "http://127.0.0.1:8010";

export interface ModelSpec {
  name: string;
  display_name: string;
  family: string;
  test_accuracy: number;
  input_type: string;
}

export interface ElementPrediction {
  global_id: string;
  ifc_class: string;
  name: string | null;
  predicted_class: string | null;
  confidence: number | null;
  had_geometry: boolean;
}

export interface PredictResponse {
  model: string;
  total_count: number;
  unclassified_count: number;
  counts_by_class: Record<string, number>;
  predictions: ElementPrediction[];
  elapsed_seconds: number;
}

export interface JobStatus {
  status: "running" | "done" | "error";
  progress: number; // 0-100
  processed: number;
  total: number;
  elapsed_seconds: number;
  result?: PredictResponse;
  error?: string;
}

export const api = {
  async listModels(): Promise<ModelSpec[]> {
    const res = await fetch(`${BASE_URL}/api/models`);
    if (!res.ok) throw new Error(`Failed to load models (${res.status})`);
    return res.json();
  },

  async listClasses(): Promise<string[]> {
    const res = await fetch(`${BASE_URL}/api/classes`);
    if (!res.ok) throw new Error(`Failed to load classes (${res.status})`);
    return res.json();
  },

  async startPredict(file: File, model: string): Promise<string> {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${BASE_URL}/api/predict/start?model=${encodeURIComponent(model)}`, {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({ detail: `Server returned ${res.status}` }));
      throw new Error(body.detail || `Server returned ${res.status}`);
    }
    const data = await res.json();
    return data.job_id;
  },

  async predictStatus(jobId: string): Promise<JobStatus> {
    const res = await fetch(`${BASE_URL}/api/predict/status/${jobId}`);
    if (!res.ok) throw new Error(`Failed to poll job status (${res.status})`);
    return res.json();
  },

  // Polls until the job finishes (done or error), calling onProgress after
  // every poll so the caller can drive a progress bar.
  async predict(file: File, model: string, onProgress?: (status: JobStatus) => void): Promise<PredictResponse> {
    const jobId = await this.startPredict(file, model);
    for (;;) {
      const status = await this.predictStatus(jobId);
      onProgress?.(status);
      if (status.status === "done" && status.result) return status.result;
      if (status.status === "error") throw new Error(status.error || "Classification failed");
      await new Promise((resolve) => setTimeout(resolve, 400));
    }
  },
};
