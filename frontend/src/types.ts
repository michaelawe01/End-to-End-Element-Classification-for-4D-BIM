export interface ModelSummary {
  id: number;
  filename: string;
  original_name: string;
  path: string;
  uploaded_at: string;
  schema_version: string;
  element_count: number;
  unique_classes_json: string;
  unique_classes: Record<string, number>;
  labeled_count: number;
  unlabeled_count: number;
  geometry_warm: boolean;
  geometry_warm_progress: number;
  geometry_warm_total: number;
  // True only while a warm pass is actively running right now - distinct
  // from geometry_warm (which stays false for any model that's simply never
  // been opened yet, since warming is lazy/on-demand, not eager at upload).
  geometry_warming: boolean;
}

export interface ElementRow {
  model_id: number;
  global_id: string;
  ifc_class: string | null;
  predefined_type: string | null;
  name: string | null;
  object_type: string | null;
  label: string | null;
  labeled_at: string | null;
}

export interface ClassBudget {
  class_name: string;
  target_count: number;
  current_count: number;
  distinct_models: number;
  per_model_cap: number;
  is_full: boolean;
  ungated: boolean;
  enforce_diversity: boolean;
}

export interface ClassBreakdown {
  ifc_class: string;
  total: number;
  labeled: number;
}

export interface DatasetStatus {
  budgets: Record<string, ClassBudget>;
  min_models_per_class: number;
  enforce_model_diversity: boolean;
}

export interface ElementFeatures {
  [key: string]: unknown;
}

export interface ElementMesh {
  verts?: number[][];
  faces?: number[][];
  normals?: number[][];
  fine_face_centers?: number[][];
  fine_face_normals?: number[][];
  fine_face_areas?: number[];
  obb_center?: number[];
  obb_axes?: number[][];
  obb_extents?: number[];
}

export interface ElementDetail {
  model_id: number;
  global_id: string;
  label: string | null;
  // Set to the merged record's key if this element was consumed by a merge
  // (see app/merge.py) - it can't be classified on its own anymore.
  merged_into?: string | null;
  features: ElementFeatures;
  mesh: ElementMesh;
}

export interface LabelRecord {
  key: string;
  model_id: number | null;
  model_original_name: string | null;
  source_filename: string;
  global_id: string;
  label: string;
  classified_at: string | null;
  geometry_npz_path: string;
  ifc_class?: string;
  name?: string | null;
  [key: string]: unknown;
}

// Target classes are configured server-side (app/config.py TARGET_CLASSES)
// and fetched at runtime via api.datasetClasses() - not hardcoded here, so
// the two never drift out of sync.
