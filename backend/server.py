from contextlib import asynccontextmanager
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")

from fastapi import FastAPI, APIRouter
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List
import uuid
from datetime import datetime, timezone

from routers.auth import router as auth_router
from routers.datasets import router as datasets_router, SAMPLE_DATASETS
from routers.cleaning import router as cleaning_router
from routers.visualizations import router as viz_router
from routers.automl import router as automl_router
from routers.explainability import router as explainability_router
from routers.copilot import router as copilot_router
from routers.reports import router as reports_router
from routers.mlops import router as mlops_router

from lib.db import db, ensure_indexes
from lib.dataset_store import register_default_loader, register_prewarm_hook, store_dataframe
from services.profiler import profile_dataframe
import pandas as pd

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")


def _seed_default_healthcare() -> None:
    if "healthcare" in SAMPLE_DATASETS:
        spec = SAMPLE_DATASETS["healthcare"]
        df = pd.DataFrame(spec["records"])
        df.attrs["id"] = "preview-healthcare-cohort"
        df.attrs["name"] = spec["name"]
        profile = profile_dataframe(df, spec["name"], "Default Clinical Workspace", "CSV")
        profile.id = "preview-healthcare-cohort"
        store_dataframe("preview-healthcare-cohort", df, profile.model_dump())


def _prewarm_dataset_engines(dataset_id: str, df: pd.DataFrame, profile_dict: dict) -> None:
    """Pre-warms AutoML, XAI, and Tabular DL caches in a background daemon thread."""
    if os.environ.get("DATAPILOT_DISABLE_PREWARM") == "1":
        return

    import threading
    from routers.automl import cache_automl_run, get_cached_automl_run
    from routers.explainability import get_cached_xai_for_df
    from services.automl_engine import run_automl_pipeline
    from services.deep_learning import get_cached_tabular_dl, run_tabular_deep_learning

    def _worker() -> None:
        target_col = profile_dict.get("suggested_target")
        try:
            if get_cached_automl_run(dataset_id) is None:
                run_res = run_automl_pipeline(df, target_col)
                cache_automl_run(dataset_id, run_res)
        except Exception:
            pass
        try:
            get_cached_xai_for_df(dataset_id, df, target_col)
        except Exception:
            pass
        try:
            if get_cached_tabular_dl(dataset_id) is None:
                run_tabular_deep_learning(df, dataset_id=dataset_id, target_col=target_col)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True, name=f"prewarm-{dataset_id[:12]}").start()


register_default_loader(_seed_default_healthcare)
register_prewarm_hook(_prewarm_dataset_engines)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await ensure_indexes()
    # Seed default healthcare workspace dataset in a background thread so the
    # server becomes ready immediately without blocking on profiling I/O.
    import asyncio
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _seed_default_healthcare)
    yield


app = FastAPI(
    title="DataPilot AI — Universal Data Analytics, AutoML & Explainable AI Platform",
    description="Enterprise-grade AI analytics, automated data cleaning, 50+ visualizations, 20+ ML models, XAI, and MLOps.",
    lifespan=lifespan,
)

# Main API router under /api
api_router = APIRouter(prefix="/api")
api_router.include_router(auth_router)
api_router.include_router(datasets_router)
api_router.include_router(cleaning_router)
api_router.include_router(viz_router)
api_router.include_router(automl_router)
api_router.include_router(explainability_router)
api_router.include_router(copilot_router)
api_router.include_router(reports_router)
api_router.include_router(mlops_router)


class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class StatusCheckCreate(BaseModel):
    client_name: str


@api_router.get("/")
async def root():
    return {
        "status": "online",
        "platform": "DataPilot AI",
        "version": "2.0.0-enterprise",
        "capabilities": [
            "Data Profiling & Quality Scores",
            "Automated Data Cleaning & Outlier Imputation",
            "Descriptive Stats & Hypothesis Testing",
            "Universal 50+ Visualization Engine",
            "AutoML Engine (Regression, Classification, Clustering, TimeSeries)",
            "Explainable AI (SHAP, LIME, PDP, Permutation)",
            "PyTorch Tabular Deep Learning (TabularMLP, TabularResNet, Autoencoder)",
            "Dataset AI Copilot & SQL/Python Generator",
            "Executive PDF Report Generator",
            "MLOps, Model Registry & Real-Time Analytics",
        ],
    }


@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.model_dump()
    status_obj = StatusCheck(**status_dict)
    _ = await db.status_checks.insert_one(status_obj.model_dump())
    return status_obj


@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find().to_list(100)
    return [StatusCheck(**s) for s in status_checks]


app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app.include_router(api_router)

# Serve built React SPA when deployed as a single web service (e.g., Render Python Web Service)
FRONTEND_DIST = ROOT_DIR.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(FRONTEND_DIST.resolve())):
            headers = (
                {"Cache-Control": "public, max-age=31536000, immutable"}
                if full_path.startswith("assets/")
                else None
            )
            return FileResponse(str(candidate), headers=headers)
        return FileResponse(
            str(FRONTEND_DIST / "index.html"),
            headers={"Cache-Control": "no-cache"},
        )
