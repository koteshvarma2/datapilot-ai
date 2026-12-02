# DataPilot AI — Platform Specification

## Overview
DataPilot AI is an interactive data analytics, AutoML, and explainable ML command-center dashboard designed for end-to-end exploratory analysis, automated preprocessing, statistical testing, modeling, interpretability, reporting, and MLOps monitoring.

## Data Model & Persistence
- `DatasetProfile`: stored in `db.dataset_profiles` (MongoDB or in-memory fallback) and returned by ingestion/cleaning APIs with `id`, source metadata, row/column counts, composite health/quality/completeness/uniqueness/consistency/readiness scores, missing/duplicate/anomaly counts, column profiles, histogram and category distributions, correlation matrices, insights, and sample preview rows.
- `CleanResult`: returned by `POST /api/clean/` with `dataset_id`, cleaned dimensions, imputed/outlier/feature counts, pipeline step log, preview rows, and `updated_profile`.
- `AutoMLRun`: cached per `dataset_id` so switching between datasets preserves isolated leaderboards, feature importances, and evaluation visuals.
- Startup lifecycle seeds the default `preview-healthcare-cohort` dataset automatically.

## Implemented Capabilities
1. **Universal Data Ingestion**: Drag-and-drop CSV, Excel (`.xlsx`/`.xls`), JSON, Parquet, TXT/TSV, and R Datasets (`.r`, `.rds`, `.rdata`/`.rda`) up to **2 GB** via chunked streaming upload, 8 domain sample generators, and remote source connectors (REST API, Google Sheets, SQL, MongoDB).
2. **Automated Data Cleaning**: Imputation (`median`, `mean`, `mode`, `knn`, `drop`), outlier handling (`iqr`, `zscore`, `isolation_forest`, `none`), deduplication toggle, scaling (`standard`, `minmax`, `robust`, `none`), and encoding (`onehot`, `label`, `ordinal`, `target`).
3. **Statistical Inference & 50+ Visualizations**: Descriptive moments, Welch T-Test, ANOVA, Chi-Square, Mann-Whitney U, Pearson/Spearman/Kendall heatmaps, and multi-tab Recharts visualizations across Basic, Advanced, Business, Time Series, and Geospatial views.
4. **AutoML & Explainability**: Multi-model tournament leaderboard with inspectable candidate metrics/hyperparameters, confusion matrix / residual scatter / elbow plots, SHAP (Beeswarm, Waterfall, Force), LIME, PDP/ICE, Permutation Importance, and PyTorch Tabular Deep Learning (`TabularResNet`, `TabularMLP`, `TabularAutoencoder`) with epoch loss curves, input-gradient attributions, anomaly detection, and live What-If inference.
5. **Copilot, Auth/API Key Vault, PDF Reports & MLOps**: Account Sign Up / Sign In (`httpOnly` JWT sessions + encrypted per-account API keys for Gemini/OpenAI/Groq/Custom LLMs, plus manual guest session key fallback), Dataset Q&A with SQL/Python code generation, 8-domain business insights, downloadable ReportLab PDF executive reports (`GET /api/reports/pdf`), model deployment registry, KS/PSI drift monitoring, live REST prediction console, and streaming telemetry.
6. **Theme Switcher**: Header theme selector supporting **Light**, **Dark**, and **System** (`prefers-color-scheme`) modes with persistent preference and theme-synchronized charts.
