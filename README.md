# DataPilot AI 🚀
### Universal Data Analytics, AutoML, Explainable AI & MLOps Platform

![Platform](https://img.shields.io/badge/Platform-DataPilot%20AI-00f2fe?style=for-the-badge)
![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React%2019-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![Tailwind](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)

> **Live App:** [https://datapilot-ai-2nhz.onrender.com/](https://datapilot-ai-2nhz.onrender.com/)

> **New to this project?** This guide explains **what DataPilot AI is**, **how it works under the hood (functional principles & working process)**, its **complete architecture**, and a **step-by-step "How to Use This Project" manual** so anyone—from first-time users to engineers—can run, analyze datasets, and export complete one-by-one results immediately.

---

## 🧭 What Is DataPilot AI? (For First-Time Readers)

DataPilot AI is an end-to-end, full-stack **no-code / low-code Data Science & Machine Learning Command Center**.

Normally, turning a raw spreadsheet or database table into cleaned data, statistical tests, charts, trained ML models, model explanations (SHAP/LIME), business insights, and a production REST prediction endpoint requires dozens of scripts across Jupyter Notebooks. **DataPilot AI brings the entire pipeline into one web workspace**:

- **Zero external database setup required**: Works right out of the box using a built-in async in-memory store (with optional MongoDB persistence).
- **Immediate startup workspace**: Seeds a default clinical dataset (`preview-healthcare-cohort`) at boot so every section is live the moment you open the browser.
- **Full-lifecycle coverage**: Covers ingestion, profiling, cleaning, inferential statistics, 50+ interactive visualizations, AutoML model tournaments, Explainable AI, PyTorch tabular deep learning & autoencoder anomaly detection, conversational insights, MLOps drift tracking, and complete 10-section PDF & JSON exports.

---

## 🔬 Functional Principles

DataPilot AI is built around seven core engineering and analytical principles:

1. **Dataset-Centric Pipeline (`dataset_id` Continuity)**
   Every uploaded file, sample dataset, or cleaned output receives a unique `dataset_id` stored in the backend DataFrame & Profile Registry (`backend/lib/dataset_store.py`). Every downstream call (cleaning, statistics, visualizations, AutoML, SHAP/LIME, MLOps drift, and PDF/JSON exports) reads from the active `dataset_id`, ensuring all modules stay synchronized on the same data snapshot.
2. **Idempotent, Non-Destructive Cleaning**
   Running the Data Cleaning pipeline creates an updated cleaned profile (`Cleaned - <name>`) with a new `dataset_id` and updates the live dashboard profile in place, preserving previous snapshots in the store and preventing accidental corruption of earlier runs.
3. **Automated Schema & Problem-Type Detection**
   Upon ingest (`backend/services/profiler.py`), columns are automatically classified into `numeric`, `categorical`, `datetime`, or `text`. The profiler detects the likely ML target column and classifies the task (Binary Classification, Multiclass Classification, Regression, Clustering, or Time Series) alongside five composite health scores: **Completeness**, **Uniqueness**, **Consistency**, **Data Quality**, and **ML Readiness**.
4. **Statistical Rigor & Finite-Number Guards**
   Descriptive moments (mean, median, mode, variance, std dev, skewness, kurtosis), correlation matrices (Pearson, Spearman, Kendall Tau), and inferential tests (Welch's T-Test, One-Way ANOVA, Chi-Square, Mann-Whitney U) normalize non-finite values (`NaN`, `Inf`) safely so JSON serialization and UI rendering never crash on skewed or sparse real-world data.
5. **Leak-Free, Cached Multi-Model AutoML Benchmarking**
   AutoML evaluations (`backend/routers/automl.py`, `backend/services/automl_engine.py`) fit `StandardScaler` inside cross-validated/split training folds (preventing data leakage), use `CalibratedClassifierCV(SVC(...), ensemble=False)` for calibrated SVM probabilities without `FutureWarning`, compute true macro-averaged multiclass specificity, CV F1 Score, and symmetric MAPE, and cache results per `dataset_id`.
6. **Transparent Live Computation vs. Reference Simulation**
   - **Live computation on your data**: Headerless `.data`/`.dat` & schema profiling, quality scoring, cleaning/imputation/scaling/encoding (auto-preserving categorical classification targets), descriptive stats, hypothesis tests, correlation matrices, edge-case-safe visualizations (including scaled/Z-scored datasets), AutoML training/metrics, stratified full-dataset mean-ablation SHAP/Permutation/LIME/PDP computations, PyTorch Tabular Deep Learning (`TabularResNet`, `TabularMLP`, and `TabularAutoencoder` with real epoch loss curves, input-gradient attributions, anomaly detection, and live What-If neural inference), PSI & KS-test drift detection, and full 10-section PDF & JSON exports (with coloured Section 6 visualizations and Section 9 PyTorch loss curve plots).
   - **Built-in reference / simulated components** (no external GPU cloud, Kafka cluster, or remote weights required offline): Real-time Kafka/Flink stream rate counters (`backend/services/mlops_engine.py`) and fallback demo datasets if an external SQL/Mongo/HTTP remote connector cannot be reached (`backend/routers/datasets.py`).
7. **Complete One-by-One Results Traceability**
   Download **either** the **Complete Dataset Analytics PDF** (`/api/reports/pdf`, covering Sections `1`–`10` sequentially with full-color Section 6 charts and Section 9 PyTorch tabular neural benchmarks/loss curves) or **Complete JSON** (`/api/reports/json`) strictly synchronized to your active `dataset_id`.

---

## ⚙️ Working Process (End-to-End Lifecycle)

When you interact with DataPilot AI, data moves cleanly through these stages:

```text
[1. Ingest Data] ──▶ [2. Profile & Score] ──▶ [3. Clean & Transform]
        │                                               │
        ▼                                               ▼
[4. Statistical Tests] ──▶ [5. 50+ Visualizations] ──▶ [6. AutoML Tournament]
                                                               │
                                                               ▼
[10. Complete PDF / JSON Exports] ◀── [9. MLOps & Drift] ◀── [7. XAI + 8. Tabular DL / Copilot]
```

1. **Ingest**: Upload a local file up to **2 GB** (`CSV`, `DATA/DAT` including headerless datasets like `iris.data`, `XLSX/XLS`, `JSON`, `Parquet`, `TXT/TSV`, and R datasets `.R`, `.RDS`, `.RData`), click one of 8 preset datasets, or connect via the Data Sources modal. Large files (>32 MB) upload in 16 MB streamed chunks with progress tracking.
2. **Profile**: Backend computes column dtypes, missingness, duplicates, IQR anomalies, histograms, category breakdowns, 3 correlation matrices, and exposes `/api/datasets/rows/{dataset_id}` so the Raw Data Preview grid displays **all records** (not capped at 10) in a scrollable table.
3. **Clean**: Configure missing-value imputation, outlier handling, row deduplication, feature scaling, and categorical encoding; the frontend automatically swaps to the updated profile.
4. **Analyze & Visualize**: Inspect descriptive moments, hypothesis test p-values, and charts across 5 interactive categories (`Basic`, `Advanced`, `Business`, `Time Series`, `Geospatial`).
5. **Model & Explain**: Run AutoML (`Run AutoML Tournament`), inspect the **Prediction Output Explorer** with user-adjustable **Rows** and **Columns** controls (`/api/automl/predictions`), then examine global SHAP feature importance, single-row Waterfall breakdowns, LIME local rules, Permutation Importance, PDP/ICE curves, and Section 08 PyTorch Tabular Deep Learning (`TabularResNet`, `TabularMLP`, `TabularAutoencoder`).
6. **Operationalize & Export**: Paste a Google Gemini or Apify API key directly in the Copilot bar to test & automatically store it in `backend/.env` (`/api/copilot/test-key`, `/api/copilot/save-key`), ask the Dataset Copilot questions (receives SQL + Python snippets), deploy a model to `/api/mlops/predict/{deployment_id}`, check PSI/KS data drift, or click **Export PDF** / **Results JSON** to download the full 10-section report (including **First 5 & Last 5** dataset sample records in Section 3 and sample REST payload features in Section 10).

---

## 🏗 Project Architecture

### Visual Architecture Diagrams

- [Working Architecture Flowchart (Light View)](docs/datapilot-architecture-flowchart.png)
- [Full 4-Layer System Architecture (Dark Technical View)](docs/datapilot-architecture.png)

### System Architecture Diagram

```mermaid
flowchart LR
    User["User Browser<br/>Light / Dark / System UI"] --> Vite["React 19 + Vite Frontend<br/>http://localhost:3000"]
    Vite -->|"/api/* proxy"| FastAPI["FastAPI Backend<br/>http://localhost:8000"]

    subgraph Backend ["FastAPI Modular Service Layer"]
        FastAPI --> Routers["API Routers<br/>datasets | cleaning | visualizations<br/>automl | explainability | copilot | mlops | reports"]
        Routers --> Services["Core Engines<br/>Profiler, Cleaner, Stats, Viz,<br/>AutoML, XAI, Copilot, MLOps, ReportLab PDF"]
        Services --> Store["Dataset & AutoML Cache<br/>backend/lib/dataset_store.py"]
        Routers --> DB["Async Persistence Layer<br/>backend/lib/db.py"]
    end

    DB -->|"Default"| MemDB["Built-In In-Memory Store"]
    DB -.->|"Optional (USE_REAL_MONGO=true)"| Mongo["MongoDB (Motor)"]
```

### Layer Breakdown

- **Frontend (`frontend/`)**: Built with **React 19**, **TypeScript**, **Vite 8**, **Tailwind CSS v4**, **TanStack Query**, **Recharts**, **Lucide Icons**, and **Sonner** notifications.
  - Pre-paint theme script in `frontend/index.html` + `ThemeProvider` (`frontend/src/lib/theme.tsx`) manage `light`, `dark`, and `system` modes without theme flicker.
  - Responsive layout in `frontend/src/pages/Home.tsx` includes a collapsible **Left Open/Close Navigation Bar** (docked rail on desktop, slide-over drawer with backdrop on tablet/mobile) and theme-aware charts across every section component.
- **Backend (`backend/`)**: Built with **FastAPI**, **Pydantic v2**, **Pandas**, **NumPy**, **SciPy**, **scikit-learn**, **XGBoost**, **LightGBM**, **PyTorch**, **OpenCV**, **Pillow**, and **ReportLab**.
  - On boot (`backend/server.py`), the `lifespan` handler checks database indexes and seeds `preview-healthcare-cohort` immediately.
  - Dual-mode persistence (`backend/lib/db.py`) runs in-memory by default (`InMemoryDatabase`) and connects to MongoDB via Motor only if `USE_REAL_MONGO=true` and `MONGO_URL` are configured.

### Complete Directory Structure

```text
DATAPILOT/
├── backend/
│   ├── lib/
│   │   ├── dataset_store.py        # Active DataFrame & DatasetProfile registry
│   │   ├── dates.py                # UTC & timestamp helpers
│   │   └── db.py                   # Async InMemoryDatabase with optional MongoDB (Motor)
│   ├── models/
│   │   └── analytics.py            # Pydantic v2 schemas for profiles, AutoML, XAI, MLOps
│   ├── routers/
│   │   ├── automl.py               # POST /run, GET /latest, GET /predictions (adjustable rows/cols)
│   │   ├── cleaning.py             # POST /api/clean/, GET /api/clean/stats
│   │   ├── copilot.py              # /chat, /insights, /key-status, /save-key, /test-key (.env sync)
│   │   ├── datasets.py             # /analyze, /sample/{kind}, /remote-ingest, /profile/{id}, /rows/{id}
│   │   ├── explainability.py       # GET /xai, /deep-learning; POST /deep-learning/train & /predict
│   │   ├── mlops.py                # /deployments, /deploy, /predict/{id}, /drift, /stream
│   │   ├── reports.py              # GET /api/reports/pdf & /api/reports/json
│   │   └── visualizations.py       # GET /api/visualizations/all & /{category}
│   ├── services/
│   │   ├── automl_engine.py        # Leak-free AutoML, CalibratedSVC, macro specificity & sMAPE
│   │   ├── cleaner.py              # Imputation, target preservation, outlier/scaling/encoding
│   │   ├── copilot_engine.py       # Context Q&A, SQL/Python generation & 8 business insights
│   │   ├── deep_learning.py        # PyTorch TabularResNet, TabularMLP & Autoencoder anomaly engine
│   │   ├── mlops_engine.py         # PSI + KS drift analysis, deployment registry, stream telemetry
│   │   ├── pdf_chart_renderer.py   # Headless Matplotlib full-color PNG chart & DL loss renderer for PDF
│   │   ├── pdf_generator.py        # ReportLab Complete Results PDF (Sections 1–10)
│   │   ├── profiler.py             # CSV/DATA/DAT headerless detection, profiling & correlations
│   │   ├── stats_engine.py         # Descriptive moments & Welch/ANOVA/Chi-Square/Mann-Whitney
│   │   ├── viz_engine.py           # 5-category edge-case-safe chart data generator
│   │   └── xai_engine.py           # SHAP, LIME, Permutation Importance, PDP & ICE curves
│   ├── tests/
│   │   ├── conftest.py
│   │   └── test_platform.py        # FastAPI end-to-end integration test suite (14 tests)
│   ├── .env                        # Local backend environment config
│   ├── requirements.txt            # Python dependencies
│   └── server.py                   # FastAPI entrypoint, CORS, lifespan seeding
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── ui/                 # Reusable UI primitives (Button, Badge, Tabs, Sonner, variants.ts)
│   │   │   ├── AutoMLSection.tsx
│   │   │   ├── CopilotSection.tsx
│   │   │   ├── DataCleaningSection.tsx
│   │   │   ├── DataSourcesModal.tsx
│   │   │   ├── DeepLearningSection.tsx
│   │   │   ├── MLOpsSection.tsx
│   │   │   ├── OneClickPipelineModal.tsx
│   │   │   ├── StatisticalSection.tsx
│   │   │   ├── VisualizationsSection.tsx
│   │   │   └── XAISection.tsx
│   │   ├── lib/
│   │   │   ├── api.ts              # Typed fetch wrapper over /api
│   │   │   ├── chart-theme.ts      # High-contrast Light / Dark chart palettes & tooltips
│   │   │   ├── lucide-react.tsx    # Lucide & brand icon exports
│   │   │   ├── recharts.tsx        # Chart wrappers
│   │   │   ├── theme-context.ts    # Theme context & useTheme hook
│   │   │   └── theme.tsx           # Light / Dark / System theme provider & system listener
│   │   ├── pages/
│   │   │   └── Home.tsx            # Command center, left open/close sidebar, header & sections
│   │   ├── types/
│   │   │   └── analytics.ts        # Shared TypeScript interfaces matching Pydantic models
│   │   ├── App.tsx                 # React Query provider & global Toaster
│   │   ├── index.css               # Tailwind v4 design tokens for Light & Dark themes
│   │   └── main.tsx                # React mount wrapped in ThemeProvider
│   ├── index.html                  # Pre-paint theme detection script
│   ├── package.json
│   └── vite.config.ts              # Dev server on :3000 with /api -> :8000 proxy
├── docs/
│   ├── datapilot-architecture-flowchart.png      # Vertical working architecture flowchart
│   ├── datapilot-working-architecture-normal.png # Light presentation working architecture diagram
│   └── datapilot-architecture.png                # 4-layer dark technical system architecture
├── tests/
│   └── playwright.config.ts        # Browser E2E test configuration
├── .env.example                    # Example environment configuration
├── .vscode/settings.json           # Suppresses false CSS lint warnings on Tailwind v4 rules
├── run.py                          # Cross-platform launcher (recommended)
├── run.bat / start.bat             # Windows batch launchers
├── run.ps1                         # PowerShell launcher
├── stop.bat                        # Stops backend (:8000) & frontend (:3000 / :5173)
└── README.md
```

---

## 📖 How to Use This Project (Complete Step-by-Step Usage Guide)

### Step 0 — Prerequisites & One-Time Setup

Ensure you have:
- **Python 3.11+** (tested on Python 3.13)
- **Node.js 20+** and **npm** (on Windows typically installed in `C:\Program Files\nodejs`)

Install dependencies once before your first run:
```powershell
# 1. Backend dependencies (plus torch + opencv-python for PyTorch Grad-CAM++ vision analysis)
cd backend
pip install -r requirements.txt
pip install torch opencv-python

# 2. Frontend dependencies
cd ..\frontend
npm install
```

### Step 1 — Start the Application

From the project root (`DATAPILOT/`), choose **any** of the launchers below:

- **Cross-Platform Python Launcher (Recommended)**:
  ```bash
  python run.py
  ```
- **Windows Double-Click / Command Prompt**:
  ```cmd
  run.bat
  ```
- **Windows PowerShell**:
  ```powershell
  .\run.ps1
  ```

Wait a few seconds for both services to boot:
- **Dashboard UI**: `http://localhost:3000` (opens automatically)
- **Backend API & Swagger Docs**: `http://localhost:8000` (`http://localhost:8000/docs`)

To stop all services on Windows later, run:
```cmd
stop.bat
```

---

### Step 2 — Navigate the Top Header, Left Open/Close Bar & Theme Switcher

Once `http://localhost:3000` loads, familiarize yourself with the workspace controls:
1. **Left Side Open Bar / Close Bar**:
   - Use the single **`Close Bar`** / **`Open Bar`** button in the top-left header to collapse or reopen the left navigation sidebar at any time (on smaller screens, tapping outside the drawer also closes it).
   - On smaller screens/tablets, clicking **`Open Bar`** slides the navigation drawer out with a backdrop overlay.
2. **Theme Switcher (`Light` / `Dark` / `System`)**:
   - Located in the header bar. Choose **Light** for crisp daytime reading, **Dark** for the dark command-center palette, or **System** to automatically match your operating system's appearance.
3. **Module Quick Jump**:
   - Click any item (`01 / Ingest Overview` through `10 / MLOps & Real-Time`) in the left sidebar to jump directly to that section.

---

### Step 3 — Load Your Own Dataset (or Explore Built-In Samples)

You have three ways to supply data:
1. **Immediate Default Workspace**: On startup, DataPilot AI pre-loads **`Clinical Patient Outcomes · EHR Cohort`** so all panels work immediately.
2. **Upload Your Own File (up to 2 GB)**:
   - Drag and drop a `.csv`, `.data`, `.dat`, `.xlsx`, `.xls`, `.json`, `.parquet`, `.txt`/`.tsv`, `.r`, `.rds`, or `.rdata` file onto the **Upload Data Workspace** dropzone in **Section 01**, OR click **`Select Local File`**, then click **`Run Analysis`**. Large files stream cleanly via chunked upload up to 2 GB, and headerless datasets (such as UCI `iris.data`) are automatically detected and assigned clean attribute names (`feature_1..feature_N`, `target_class`).
3. **8 Instant Domain Presets / Remote Connectors**:
   - Click any preset chip (**Healthcare**, **Financial**, **E-commerce**, **IoT Sensors**, **Time Series**, **Computer Vision**, **Text / NLP**, **Acoustic Audio**), OR click **`Data Sources`** in the header to test remote REST API / Google Sheets CSV URLs / connector presets.

---

### Step 4 — Inspect Automated Data Profiling (`02 / Automated Profiling`)

Review the generated diagnostic panels:
- **5 Composite Quality Scorecards**: Data Quality, Completeness, Uniqueness, Consistency, and ML Readiness.
- **Attribute Profile Breakdown Table**: Inspect every column's detected dtype, missing count/%, cardinality, mean, `[min .. max]` bounds, and sample values.
- **Raw Data Preview**: Inspect the sample rows loaded into memory.

---

### Step 5 — Clean & Preprocess Data (`03 / Data Cleaning`)

1. Choose your preprocessing strategy:
   - **Missing Value Imputation**: `median`, `mean`, `mode`, `knn`, or `drop`
   - **Outlier Treatment**: `iqr`, `zscore`, `isolation_forest`, or `none`
   - **Deduplicate Rows**: Toggle `Enabled` / `Disabled`
   - **Feature Scaling**: `standard`, `minmax`, `robust`, or `none`
   - **Categorical Encoding**: `onehot`, `ordinal`, `label`, or `target`
2. Click **`Execute Cleaning Pipeline`**.
3. DataPilot updates missing/duplicate counts, logs exact transformations, and automatically refreshes the active dashboard profile with the newly cleaned dataset.

---

### Step 6 — Explore Statistical Inference & 50+ Visualizations (`04` & `05`)

- **Section 04 (Statistical Inference)**: Review automated **Welch T-Test**, **One-Way ANOVA**, **Chi-Square**, and **Mann-Whitney U** p-values/conclusions, switch between **Pearson / Spearman / Kendall Tau** correlation heatmaps, and examine per-column descriptive moments.
- **Section 05 (Visualizations — 52 Charts across 5 Paradigms)**: Switch across the 5 tabs (**Basic `12`**, **Advanced `12`**, **Business & KPI `10`**, **Time Series `10`**, **Geospatial `8`** = **52 Visualizations**) to explore histograms with adaptive decimal bins, evenly sampled strip/scatter/pair plots across all classes, concentric Sunburst rings, proportional Treemap mosaics, Normal Q-Q calibration, Variance Decomposition, EWMA process control, CUSUM drift trajectories, OLS+EMA Forecasts, and territory/POP intelligence. Every single one of all **52 charts** is also rendered in full color inside **Section 6** of the Complete Dataset PDF.

---

### Step 7 — Run AutoML & Inspect Winning Models (`06 / AutoML Leaderboard`)

1. (Optional) Choose a specific **Target Column** or **Problem Type** (`Auto`, `Classification`, `Regression`, `Clustering`), or click **`Run AutoML Tournament`**.
2. Review the ranked model leaderboard (`Random Forest`, `XGBoost`, `LightGBM`, `Logistic/Linear`, `Gradient Boosting`, etc.).
3. Click **`Inspect`** on any row in the leaderboard to open the candidate inspector showing its full validation metrics and tuned hyperparameters alongside feature importance and diagnostic charts.

---

### Step 8 — Inspect Explainable AI & Deep Learning (`07` & `08`)

- **Section 07 (Explainable AI)**: Switch across **Beeswarm**, **Waterfall**, **Force**, **LIME Rules**, **Partial Dependence (PDP/ICE)**, and **Global SHAP** tabs to understand *why* the model predicts what it does globally and on individual records.
- **Section 08 (PyTorch Tabular Deep Learning)**: Train and benchmark **TabularResNet**, **TabularMLP**, and **TabularAutoencoder** directly on your active dataset. Customize `Epochs`, `Hidden Width`, `Learning Rate`, `Dropout`, and `Target Column`, inspect epoch training/validation loss curves and PyTorch layer graphs, compare `|Input × Gradient|` feature saliency, explore 95th-percentile Autoencoder reconstruction anomaly scores, and test custom feature overrides in the **Neural What-If Simulator**.

---

### Step 9 — Query the Dataset Copilot & Insights (`09 / AI Copilot & Insights`)

- Read the **8 automated Strategic Business Insights** (ranked by Impact Score and Urgency).
- Type questions into the **Dataset Chat Assistant** (for example: *"What are the most important features?"*, *"Why are sales decreasing?"*, *"Summarize customer behavior"*, or *"Generate business recommendations"*) to receive context-aware answers, copyable **SQL queries**, and **Python ML snippets**.
- **Account & Manual LLM API Keys**: Click **`Sign In / API Key`** in the header or inside Section 09 to sign up or sign in and link an API key (Gemini, OpenAI, Groq, or Custom OpenAI-compatible) to your account — it loads automatically for your session. When no account is signed in (or without a saved key), enter a **manual session API key** directly in Dataset Chat Assistant or use the built-in offline engine.

---

### Step 10 — Monitor Drift & Test Live REST Inference (`10 / MLOps & Real-Time`)

1. Click **`Deploy Champion Model`** (or use the pre-seeded deployment) to register a live production endpoint `/api/mlops/predict/{deployment_id}`.
2. Inspect **PSI** and **KS-Test** drift metrics per numeric column and simulated live streaming throughput.
3. Adjust JSON feature inputs in the **Live REST Inference Console** and click **`Send Prediction Request`** to observe real HTTP inference predictions and increment the deployment call counter.

---

### Step 11 — Run One-Click AI Data Scientist (Optional Guided Pipeline)

Click **`One-Click AI Data Scientist`** in the top header to run an interactive 14-phase pipeline progress walkthrough across your active dataset, ending with one-click access to download your complete results.

---

### Step 12 — Download Complete Dataset Results (`PDF` / `JSON`)

- **Complete Dataset Analytics PDF (`GET /api/reports/pdf`)**: Click **`Export PDF`** in the top header to download `DataPilot_Complete_Results_<dataset>.pdf` containing all 10 tabular & ML analytics sections sequentially (including full-color Section 6 charts and Section 9 PyTorch tabular deep learning benchmarks & loss curves).
- **Complete Structured JSON (`GET /api/reports/json`)**: Click **`Results JSON`** in the top header to download `DataPilot_Complete_Results_<dataset>.json`.

**Every downloaded Complete Dataset PDF includes all 10 sections one by one:**
1. **Ingest Summary & 5 Data Quality Scorecards** + Target Distribution
2. **Complete Column Schema Profile** (every column, dtype, missing count/%, unique count, mean, std, bounds)
3. **Raw Dataset Sample Preview** (first rows)
4. **Descriptive Statistical Moments** (Count, Mean, Median, Std Dev, Skewness, Kurtosis, Min/Max for every numeric column)
5. **Inferential Hypothesis Tests** (Welch T-Test, ANOVA, Chi-Square, Mann-Whitney U) & **Top Pearson Correlations**
6. **Autonomous Multi-Paradigm Visual Analytics (Coloured Charts & One-by-One Results)** across all 5 categories (`Basic`, `Advanced`, `Business & KPI`, `Time Series`, and `Geospatial`) with rendered full-color charts and computed values for every chart module
7. **Full AutoML Tournament Leaderboard** (all models, primary & secondary metrics, latency, tuned hyperparameters)
8. **Explainable AI Details** (Global SHAP ranking, Permutation Importance, single-row Waterfall breakdown, LIME local decision rules)
9. **PyTorch Tabular Deep Learning & Strategic Business Insights** (TabularResNet, TabularMLP, TabularAutoencoder benchmarks, validation loss curve chart, anomaly summary, and all 8 ranked strategic insights)
10. **MLOps Drift Monitoring (PSI & KS p-values), Stream Telemetry & Production REST API Endpoint**

---

## ☁️ Deployment (Render & Docker)

DataPilot AI is configured to deploy as a **single web service** using [Dockerfile](Dockerfile) and [render.yaml](render.yaml), where FastAPI serves both `/api/*` and the built React SPA (`frontend/dist`):

1. **Render Blueprint (Recommended)**:
   - Push to GitHub, open [Render Dashboard](https://dashboard.render.com/) → **New +** → **Blueprint**, and connect this repository.
   - Optionally set `GEMINI_API_KEY` (or leave blank and add it later in the app's Copilot bar).
   - Click **Deploy Blueprint**.
2. **Docker (Local or Any Cloud)**:
   ```powershell
   docker build -t datapilot-ai .
   docker run -p 8000:8000 -e ENVIRONMENT=production -e AUTH_SECRET=your-secret datapilot-ai
   ```

---

## 🧪 Verification & Testing

### Backend Integration Suite (15 Tests)
```powershell
cd backend
python -m pytest tests/test_platform.py -v
```

### Frontend Typecheck, Lint & Production Build
*(On Windows, ensure `C:\Program Files\nodejs` is on `PATH`)*
```powershell
cd frontend
npx tsc -b --noEmit
npx oxlint
npx vite build
```

---

## 🛠 Configuration & Troubleshooting

- **Clean Terminal Output & Thread Safety**: `backend/server.py` sets `KMP_DUPLICATE_LIB_OK=TRUE`, `LOKY_MAX_CPU_COUNT`, and filters convergence warnings to guarantee clean terminal output without noisy subprocess warnings or thread contention across `scikit-learn`, `joblib`, `PyTorch`, `OpenCV`, and `XGBoost`.
- **52 Visualizations Catalog**: All 52 visualizations (`Basic: 12`, `Advanced: 12`, `Business: 10`, `Time Series: 10`, `Geospatial: 8`) are fully rendered interactively across the 5 dashboard tabs matching the tab counters and Section 6 of the PDF report.
- **Optional MongoDB vs. Default In-Memory Mode**: By default `backend/.env` leaves `MONGO_URL` commented out, so `backend/lib/db.py` uses `InMemoryDatabase`. To connect to a real MongoDB instance, set `USE_REAL_MONGO=true`, `MONGO_URL=mongodb://localhost:27017`, and `DB_NAME=datapilot_ai` in `backend/.env`.
- **Windows `node` / `npm` not recognized**: Ensure `C:\Program Files\nodejs` is in your system `PATH` or run `run.bat` / `run.ps1`, which add Node automatically.
- **Windows OpenMP / Thread Safety (`PyTorch` + `OpenCV` + `XGBoost`)**: `backend/services/deep_learning.py` sets `KMP_DUPLICATE_LIB_OK=TRUE`, `OMP_NUM_THREADS=1`, `cv2.setNumThreads(0)`, and `torch.set_num_threads(1)` automatically to avoid native library thread conflicts.
- **Ports `3000` or `8000` already in use**: Run `stop.bat` on Windows to terminate stray Vite/Uvicorn processes before restarting.
- **Dark Mode & Light Mode Chart Readability**: Chart tooltips, axis ticks, polar/radar grids, forecast confidence bands, treemap tiles, and pie legends adapt dynamically via `frontend/src/lib/chart-theme.ts` so every chart and metric remains crisp in both themes.
- **VS Code warnings on `@theme` or `@custom-variant` in `frontend/src/index.css`**: `.vscode/settings.json` includes `"css.lint.unknownAtRules": "ignore"` for Tailwind CSS v4. Reload the VS Code window (`Ctrl+Shift+P` -> `Developer: Reload Window`) if stale diagnostics appear.

*Built with ❤️ by  **Konakanchi Kotesh***