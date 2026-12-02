export interface HistogramPoint {
  label: string;
  count: number;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  missing: number;
  missing_pct: number;
  unique: number;
  sample_values: string[];
  min_value: string | null;
  max_value: string | null;
  mean: number | null;
  std: number | null;
  skewness: number | null;
  kurtosis: number | null;
}

export interface DatasetProfile {
  id: string;
  name: string;
  source: string;
  file_type: string;
  rows: number;
  columns: number;
  memory_bytes: number;
  memory_str: string;
  completeness_score: number;
  consistency_score: number;
  uniqueness_score: number;
  data_quality_score: number;
  readiness_score: number;
  health_score: number;
  missing_cells: number;
  duplicate_rows: number;
  anomaly_count: number;
  numeric_columns: number;
  categorical_columns: number;
  datetime_columns: number;
  text_columns: number;
  detected_problem_type: string;
  suggested_target: string | null;
  target_distribution: HistogramPoint[] | null;
  column_profiles: ColumnProfile[];
  histogram_column: string | null;
  histogram: HistogramPoint[];
  category_column: string | null;
  category_breakdown: HistogramPoint[];
  correlation_columns: string[];
  pearson_matrix: number[][];
  spearman_matrix: number[][];
  kendall_matrix: number[][];
  insights: string[];
  preview: Array<Record<string, unknown>>;
}

export interface CleanOptions {
  missing_method: string;
  outlier_method: string;
  remove_duplicates: boolean;
  scaling_method: string;
  encoding_method: string;
  target_column?: string | null;
}

export interface CleanResult {
  dataset_id?: string | null;
  cleaned_rows: number;
  cleaned_columns: number;
  rows_dropped: number;
  missing_imputed: number;
  outliers_treated: number;
  features_created: number;
  pipeline_steps: string[];
  preview: Array<Record<string, unknown>>;
  updated_profile?: DatasetProfile | null;
}

export interface DescriptiveStats {
  column: string;
  count: number;
  mean: number;
  median: number;
  mode: number | null;
  variance: number;
  std_dev: number;
  skewness: number;
  kurtosis: number;
  min_val: number;
  max_val: number;
  q25: number;
  q75: number;
}

export interface HypothesisTestResult {
  test_type: string;
  name: string;
  variable_1: string;
  variable_2: string | null;
  statistic: number;
  p_value: number;
  conclusion: string;
  is_significant: boolean;
}

export interface ModelMetric {
  model_name: string;
  problem_type: string;
  primary_metric_name: string;
  primary_metric_value: number;
  metrics: Record<string, number>;
  hyperparameters: Record<string, unknown>;
  training_time_ms: number;
  rank: number;
  status: string;
}

export interface AutoMLRun {
  id: string;
  dataset_id: string;
  dataset_name: string;
  problem_type: string;
  target_column: string;
  best_model: string;
  leaderboard: ModelMetric[];
  feature_importance: Array<{ feature: string; importance: number }>;
  evaluation_visuals: {
    actual_vs_predicted?: Array<{ actual: number; predicted: number; residual: number }>;
    confusion_matrix?: { labels: string[]; matrix: number[][] };
    roc_curve?: Array<{ fpr: number; tpr: number }>;
    pr_curve?: Array<{ recall: number; precision: number }>;
    gain_curve?: Array<{ decile: string; gain: number }>;
    cluster_scatter?: Array<{ pc1: number; pc2: number; cluster: number }>;
    elbow_curve?: Array<{ k: number; inertia: number }>;
  };
  created_at: string;
}

export interface SHAPExplanation {
  feature_names: string[];
  mean_abs_shap: Array<{ feature: string; mean_shap: number }>;
  beeswarm_sample: Array<{ feature: string; shap_value: number; feature_value_normalized: number; sample_id: number }>;
  waterfall_sample: {
    base_value: number;
    prediction_value: number;
    features: Array<{ feature: string; actual_value: number; contribution: number; running_total: number }>;
  };
  dependence_sample: Array<{ feature_val: number; shap_val: number; interaction_val: number }>;
  force_plot: {
    base_value: number;
    target_value: number;
    positive_forces: Array<{ feature: string; val: number; push: number }>;
    negative_forces: Array<{ feature: string; val: number; push: number }>;
  };
}

export interface LIMEExplanation {
  instance_index: number;
  actual_value: unknown;
  predicted_value: unknown;
  features: Array<{ feature: string; rule: string; weight: number; direction: string }>;
}

export interface TabularDLArchitecture {
  architecture: "TabularResNet" | "TabularMLP" | "TabularAutoencoder" | string;
  display_name: string;
  paradigm: string;
  parameters: number;
  training_time_ms: number;
  primary_metric_name: string;
  primary_metric_value: number;
  final_train_loss: number;
  final_val_loss: number;
  metrics: Record<string, number>;
  is_best_supervised: boolean;
  layers: Array<{
    layer: string;
    layer_type: string;
    shape: string;
    params: number;
  }>;
}

export interface TabularDLLossPoint {
  epoch: number;
  mlp_train_loss: number;
  mlp_val_loss: number;
  resnet_train_loss: number;
  resnet_val_loss: number;
  ae_train_loss: number;
  ae_val_loss: number;
  mlp_val_score: number;
  resnet_val_score: number;
}

export interface TabularDLFeatureAttribution {
  feature: string;
  resnet_importance: number;
  mlp_importance: number;
  autoencoder_recon_share: number;
}

export interface TabularDLAnomalyRecord {
  row_index: number;
  recon_error: number;
  z_score: number;
  severity_ratio: number;
  is_anomaly: boolean;
  top_driver_feature: string;
  raw_values: Record<string, string | number | boolean | null>;
}

export interface TabularDLAnomalyDetection {
  threshold: number;
  flagged_count: number;
  total_evaluated: number;
  anomaly_rate_pct: number;
  mean_normal_mse: number;
  mean_anomaly_mse: number;
  recon_r2: number;
  latent_dim: number;
  error_curve: Array<{
    rank_pct: number;
    recon_error: number;
    threshold: number;
    is_anomaly: boolean;
  }>;
  feature_reconstruction_errors: Array<{
    feature: string;
    normal_mse: number;
    anomaly_mse: number;
  }>;
  top_anomalies: TabularDLAnomalyRecord[];
}

export interface TabularDLInputField {
  name: string;
  dtype: "numeric" | "categorical";
  default_value: number | string;
  min_val?: number;
  max_val?: number;
  options?: string[];
}

export interface TabularDeepLearningResponse {
  dataset_id: string;
  dataset_name: string;
  framework: string;
  device: string;
  problem_type: string;
  target_column: string;
  best_architecture: string;
  num_features: number;
  sample_count: number;
  train_samples: number;
  val_samples: number;
  hyperparameters: {
    epochs: number;
    hidden_dim: number;
    learning_rate: number;
    dropout: number;
    optimizer: string;
    scheduler: string;
  };
  architecture_comparison: TabularDLArchitecture[];
  loss_curves: TabularDLLossPoint[];
  feature_attributions: TabularDLFeatureAttribution[];
  anomaly_detection: TabularDLAnomalyDetection;
  input_schema: TabularDLInputField[];
  default_sample: Record<string, number | string>;
  created_at: string;
}

export interface TabularDLPredictResponse {
  dataset_id: string;
  problem_type: string;
  target_column: string;
  resnet_prediction: string | number;
  resnet_confidence_pct: number | null;
  mlp_prediction: string | number;
  mlp_confidence_pct: number | null;
  autoencoder_recon_error: number;
  anomaly_threshold: number;
  is_anomaly: boolean;
  top_reconstruction_driver: string;
}

export interface BusinessInsightItem {
  category: string;
  title: string;
  description: string;
  impact_score: number;
  suggested_action: string;
  urgency: string;
}

export interface AccountSession {
  authenticated: boolean;
  user_id?: string;
  name?: string;
  email?: string;
  has_api_key: boolean;
  api_key_masked?: string | null;
  api_provider?: string;
  api_model?: string;
  custom_base_url?: string;
}

export interface ChatAssistantResponse {
  reply: string;
  sql_query?: string | null;
  code_snippet?: string | null;
  chart_data?: { type: string; data: unknown } | null;
  suggested_questions: string[];
  provider_used?: string;
  model_used?: string;
  key_source?: string;
  notice?: string | null;
}

export interface TestApiKeyResponse {
  valid: boolean;
  provider: string;
  model: string;
  available_models?: string[];
  message: string;
  saved_to_env?: boolean;
  masked_key?: string | null;
}

export interface CopilotKeyStatusResponse {
  configured: boolean;
  provider: string;
  masked_key?: string | null;
  env_file: string;
}

export interface DatasetRowsResponse {
  dataset_id: string;
  total_rows: number;
  total_columns: number;
  columns: string[];
  rows: Array<Record<string, unknown>>;
}

export interface AutoMLPredictionRow {
  row_index: number;
  actual: unknown;
  predicted: unknown;
  features: Record<string, unknown>;
}

export interface AutoMLPredictionsResponse {
  target_column?: string | null;
  problem_type: string;
  total_rows: number;
  total_columns: number;
  feature_columns: string[];
  rows: AutoMLPredictionRow[];
}

export interface RunSqlResponse {
  columns: string[];
  rows: Array<Record<string, unknown>>;
  row_count: number;
  truncated: boolean;
}

export interface ModelDeploymentInfo {
  deployment_id: string;
  model_name: string;
  dataset_name: string;
  version: string;
  stage: string;
  endpoint_url: string;
  input_schema: Record<string, string>;
  created_at: string;
  total_calls: number;
  avg_latency_ms: number;
  status: string;
}

export interface DriftMetric {
  feature_name: string;
  psi_score: number;
  ks_pvalue: number;
  drift_status: string;
}

export interface ModelMonitoringReport {
  overall_drift_detected: boolean;
  data_drift_score: number;
  concept_drift_score: number;
  bias_score: number;
  performance_score: number;
  drift_details: DriftMetric[];
  timestamp: string;
}

export interface RealtimeStreamStatus {
  engine: string;
  status: string;
  records_per_second: number;
  total_streamed: number;
  latency_ms: number;
  active_predictions: number;
  rolling_anomaly_rate: number;
  recent_events: Array<{ timestamp: string; event_id: string; latency_ms: number; prediction: number; verdict: string }>;
}
