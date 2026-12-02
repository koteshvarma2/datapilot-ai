from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HistogramPoint(BaseModel):
    label: str
    count: int


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    missing: int
    missing_pct: float
    unique: int
    sample_values: List[str]
    min_value: Optional[str] = None
    max_value: Optional[str] = None
    mean: Optional[float] = None
    std: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None


class DatasetProfile(BaseModel):
    id: str
    name: str
    source: str
    file_type: str
    rows: int
    columns: int
    memory_bytes: int = 0
    memory_str: str = "0 KB"
    
    # 5 Core Quality Metrics
    completeness_score: float = 100.0
    consistency_score: float = 100.0
    uniqueness_score: float = 100.0
    data_quality_score: float = 100.0
    readiness_score: float = 100.0
    health_score: float = 100.0

    missing_cells: int
    duplicate_rows: int
    anomaly_count: int
    numeric_columns: int
    categorical_columns: int
    datetime_columns: int
    text_columns: int = 0
    
    # ML Detection & Target Analysis
    detected_problem_type: str = "Classification"
    suggested_target: Optional[str] = None
    target_distribution: Optional[List[HistogramPoint]] = None

    column_profiles: List[ColumnProfile]
    histogram_column: Optional[str] = None
    histogram: List[HistogramPoint] = []
    category_column: Optional[str] = None
    category_breakdown: List[HistogramPoint] = []
    
    # Correlation & Statistics
    correlation_columns: List[str] = []
    pearson_matrix: List[List[float]] = []
    spearman_matrix: List[List[float]] = []
    kendall_matrix: List[List[float]] = []

    insights: List[str] = []
    preview: List[Dict[str, Any]] = []


class CleanOptions(BaseModel):
    missing_method: str = "median"  # mean, median, mode, knn, drop
    outlier_method: str = "iqr"  # iqr, zscore, isolation_forest, none
    remove_duplicates: bool = True
    scaling_method: str = "standard"  # standard, minmax, robust, none
    encoding_method: str = "onehot"  # onehot, label, ordinal, target, none
    target_column: Optional[str] = None


class CleanResult(BaseModel):
    dataset_id: Optional[str] = None
    cleaned_rows: int
    cleaned_columns: int
    rows_dropped: int
    missing_imputed: int
    outliers_treated: int
    features_created: int
    pipeline_steps: List[str]
    preview: List[Dict[str, Any]]
    updated_profile: Optional[DatasetProfile] = None


class HypothesisTestResult(BaseModel):
    test_type: str  # T-Test, ANOVA, Chi-Square, Mann Whitney U
    name: str
    variable_1: str
    variable_2: Optional[str] = None
    statistic: float
    p_value: float
    conclusion: str
    is_significant: bool


class DescriptiveStats(BaseModel):
    column: str
    count: int
    mean: float
    median: float
    mode: Optional[float] = None
    variance: float
    std_dev: float
    skewness: float
    kurtosis: float
    min_val: float
    max_val: float
    q25: float
    q75: float


class ModelMetric(BaseModel):
    model_name: str
    problem_type: str
    primary_metric_name: str
    primary_metric_value: float
    metrics: Dict[str, float]
    hyperparameters: Dict[str, Any]
    training_time_ms: float
    rank: int = 1
    status: str = "trained"


class AutoMLRun(BaseModel):
    id: str
    dataset_id: str
    dataset_name: str
    problem_type: str
    target_column: str
    best_model: str
    leaderboard: List[ModelMetric]
    feature_importance: List[Dict[str, Any]]
    evaluation_visuals: Dict[str, Any]
    created_at: str


class SHAPExplanation(BaseModel):
    feature_names: List[str]
    mean_abs_shap: List[Dict[str, Any]]
    beeswarm_sample: List[Dict[str, Any]]
    waterfall_sample: Dict[str, Any]
    dependence_sample: List[Dict[str, Any]]
    force_plot: Dict[str, Any]


class LIMEExplanation(BaseModel):
    instance_index: int
    actual_value: Any
    predicted_value: Any
    features: List[Dict[str, Any]]


class TabularDLTrainRequest(BaseModel):
    dataset_id: Optional[str] = None
    target_column: Optional[str] = None
    epochs: int = Field(default=35, ge=10, le=120)
    hidden_dim: int = Field(default=64, ge=16, le=256)
    learning_rate: float = Field(default=0.005, ge=0.0005, le=0.05)
    dropout: float = Field(default=0.15, ge=0.0, le=0.5)


class TabularDLPredictRequest(BaseModel):
    dataset_id: Optional[str] = None
    features: Dict[str, Any] = Field(default_factory=dict)


class TabularDeepLearningRun(BaseModel):
    dataset_id: str
    dataset_name: str
    framework: str
    device: str
    problem_type: str
    target_column: str
    best_architecture: str
    num_features: int
    sample_count: int
    train_samples: int
    val_samples: int
    hyperparameters: Dict[str, Any]
    architecture_comparison: List[Dict[str, Any]]
    loss_curves: List[Dict[str, Any]]
    feature_attributions: List[Dict[str, Any]]
    anomaly_detection: Dict[str, Any]
    input_schema: List[Dict[str, Any]]
    default_sample: Dict[str, Any]
    created_at: str


class BusinessInsightItem(BaseModel):
    category: str  # Revenue Growth, Customer Churn, Risk Assessment, Fraud Detection, Demand Forecasting, Market Trend, Customer Segmentation, Recommendation Engine
    title: str
    description: str
    impact_score: float  # 0 to 100
    suggested_action: str
    urgency: str = "High"


class ChatHistoryItem(BaseModel):
    role: str
    content: str


class ChatMessagePayload(BaseModel):
    message: str
    dataset_id: Optional[str] = None
    api_key: Optional[str] = None
    api_provider: str = "auto"
    api_model: Optional[str] = None
    history: List[ChatHistoryItem] = Field(default_factory=list)


class ChatAssistantResponse(BaseModel):
    reply: str
    sql_query: Optional[str] = None
    code_snippet: Optional[str] = None
    chart_data: Optional[Dict[str, Any]] = None
    suggested_questions: List[str] = []
    provider_used: str = "offline-engine"
    model_used: str = "DataPilot Heuristic Engine"
    key_source: str = "none"  # "manual" | "env" | "none"
    notice: Optional[str] = None


class TestApiKeyPayload(BaseModel):
    api_key: Optional[str] = None
    api_provider: str = "auto"
    api_model: Optional[str] = None


class TestApiKeyResponse(BaseModel):
    valid: bool
    provider: str
    model: str
    available_models: List[str] = Field(default_factory=list)
    message: str
    saved_to_env: bool = False
    masked_key: Optional[str] = None


class CopilotKeyStatusResponse(BaseModel):
    configured: bool
    provider: str
    masked_key: Optional[str] = None
    env_file: str = "backend/.env"


class RunSqlPayload(BaseModel):
    dataset_id: Optional[str] = None
    sql_query: str


class RunSqlResponse(BaseModel):
    columns: List[str]
    rows: List[Dict[str, Any]]
    row_count: int
    truncated: bool = False


class ModelDeploymentInfo(BaseModel):
    deployment_id: str
    model_name: str
    dataset_name: str
    version: str
    stage: str  # Staging, Production, Archived
    endpoint_url: str
    input_schema: Dict[str, str]
    created_at: str
    total_calls: int = 0
    avg_latency_ms: float = 12.4
    status: str = "Healthy"


class DriftMetric(BaseModel):
    feature_name: str
    psi_score: float
    ks_pvalue: float
    drift_status: str  # "No Drift", "Moderate Drift", "Critical Drift"


class ModelMonitoringReport(BaseModel):
    overall_drift_detected: bool
    data_drift_score: float
    concept_drift_score: float
    bias_score: float
    performance_score: float
    drift_details: List[DriftMetric]
    timestamp: str


class RealtimeStreamStatus(BaseModel):
    engine: str  # Apache Kafka / Spark Streaming / Flink
    status: str
    records_per_second: int
    total_streamed: int
    latency_ms: float
    active_predictions: int
    rolling_anomaly_rate: float
    recent_events: List[Dict[str, Any]]
