import threading
from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from lib.dataset_store import get_dataframe
from models.analytics import AutoMLRun
from services.automl_engine import generate_batch_predictions, run_automl_pipeline

router = APIRouter(prefix="/automl", tags=["automl"])


class AutoMLRequest(BaseModel):
    dataset_id: Optional[str] = None
    target_column: Optional[str] = None
    problem_type: Optional[str] = None  # Regression, Classification, Clustering, Time Series Forecasting


_AUTOML_RUNS: Dict[str, AutoMLRun] = {}
_LATEST_AUTOML_RUN: Optional[AutoMLRun] = None
_MAX_AUTOML_RUNS = 8
_AUTOML_LOCK = threading.Lock()


def cache_automl_run(dataset_id: Optional[str], run_res: AutoMLRun) -> None:
    global _LATEST_AUTOML_RUN
    if dataset_id:
        run_res.dataset_id = dataset_id
        if dataset_id in _AUTOML_RUNS:
            del _AUTOML_RUNS[dataset_id]
        while len(_AUTOML_RUNS) >= _MAX_AUTOML_RUNS:
            _AUTOML_RUNS.pop(next(iter(_AUTOML_RUNS)), None)
        _AUTOML_RUNS[dataset_id] = run_res
    _LATEST_AUTOML_RUN = run_res


def get_cached_automl_run(dataset_id: Optional[str] = None) -> Optional[AutoMLRun]:
    if dataset_id and dataset_id in _AUTOML_RUNS:
        return _AUTOML_RUNS[dataset_id]
    if dataset_id is None:
        return _LATEST_AUTOML_RUN
    return None


@router.post("/run", response_model=AutoMLRun)
def trigger_automl_run(req: AutoMLRequest) -> AutoMLRun:
    global _LATEST_AUTOML_RUN
    df = get_dataframe(req.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found. Re-upload or select a dataset first.")

    try:
        run_res = run_automl_pipeline(df, req.target_column, req.problem_type)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AutoML pipeline error: {exc}") from exc

    cache_automl_run(req.dataset_id, run_res)
    return run_res


@router.get("/latest", response_model=AutoMLRun)
def get_latest_automl_run(dataset_id: Optional[str] = None) -> AutoMLRun:
    cached = get_cached_automl_run(dataset_id)
    if cached is not None:
        return cached

    with _AUTOML_LOCK:
        cached = get_cached_automl_run(dataset_id)
        if cached is not None:
            return cached
        df = get_dataframe(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail="No active dataset found.")

        run_res = run_automl_pipeline(df)
        cache_automl_run(dataset_id, run_res)
        return run_res


@router.get("/predictions")
def get_automl_predictions(
    dataset_id: Optional[str] = None,
    target_column: Optional[str] = None,
    problem_type: Optional[str] = None,
) -> Dict[str, Any]:
    df = get_dataframe(dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found.")
    try:
        return generate_batch_predictions(df, target_column, problem_type)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc
