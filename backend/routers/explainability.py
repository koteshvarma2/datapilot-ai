import threading
from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException

from lib.dataset_store import get_dataframe
from models.analytics import TabularDLPredictRequest, TabularDLTrainRequest
from services.deep_learning import predict_tabular_deep_learning, run_tabular_deep_learning
from services.xai_engine import compute_xai_explanations

router = APIRouter(prefix="/explainability", tags=["explainability"])
_XAI_CACHE: Dict[str, Dict[str, Any]] = {}
_XAI_LOCK = threading.Lock()


def get_cached_xai_for_df(
    dataset_id: Optional[str], df: Any, target_column: Optional[str] = None
) -> Dict[str, Any]:
    ds_key = f"{dataset_id or df.attrs.get('id', 'active')}::{target_column or ''}"
    with _XAI_LOCK:
        if ds_key in _XAI_CACHE:
            return _XAI_CACHE[ds_key]

    res = compute_xai_explanations(df, target_column)
    with _XAI_LOCK:
        while len(_XAI_CACHE) >= 8:
            _XAI_CACHE.pop(next(iter(_XAI_CACHE)), None)
        _XAI_CACHE[ds_key] = res
    return res


@router.get("/xai")
def get_xai_suite(dataset_id: Optional[str] = None, target_column: Optional[str] = None) -> Dict[str, Any]:
    df = get_dataframe(dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found.")
    return get_cached_xai_for_df(dataset_id, df, target_column)


@router.get("/deep-learning")
def get_deep_learning_explainability(
    dataset_id: Optional[str] = None,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    df = get_dataframe(dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found.")

    ds_id = dataset_id or str(df.attrs.get("id", "active-dataset"))
    try:
        return run_tabular_deep_learning(df, dataset_id=ds_id, target_col=target_column)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PyTorch Tabular DL error: {exc}") from exc


@router.post("/deep-learning/train")
def train_tabular_deep_learning(req: TabularDLTrainRequest) -> Dict[str, Any]:
    df = get_dataframe(req.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found. Re-upload or select a dataset first.")

    ds_id = req.dataset_id or str(df.attrs.get("id", "active-dataset"))
    try:
        return run_tabular_deep_learning(
            df=df,
            dataset_id=ds_id,
            target_col=req.target_column,
            epochs=req.epochs,
            hidden_dim=req.hidden_dim,
            learning_rate=req.learning_rate,
            dropout=req.dropout,
            force_retrain=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PyTorch Tabular DL training failed: {exc}") from exc


@router.post("/deep-learning/predict")
def run_tabular_deep_learning_prediction(req: TabularDLPredictRequest) -> Dict[str, Any]:
    df = get_dataframe(req.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found.")

    ds_id = req.dataset_id or str(df.attrs.get("id", "active-dataset"))
    try:
        return predict_tabular_deep_learning(df, dataset_id=ds_id, features=req.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PyTorch inference error: {exc}") from exc
