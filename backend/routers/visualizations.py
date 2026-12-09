from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException
from lib.dataset_store import get_dataframe
from services.viz_engine import generate_all_visualizations

router = APIRouter(prefix="/visualizations", tags=["visualizations"])
_VIZ_CACHE: Dict[str, Dict[str, Any]] = {}


def get_cached_viz_for_df(dataset_id: Optional[str], df: Any) -> Dict[str, Any]:
    ds_key = str(dataset_id or df.attrs.get("id", "active"))
    if ds_key not in _VIZ_CACHE:
        while len(_VIZ_CACHE) >= 8:
            _VIZ_CACHE.pop(next(iter(_VIZ_CACHE)), None)
        _VIZ_CACHE[ds_key] = generate_all_visualizations(df)
    return _VIZ_CACHE[ds_key]


def _get_cached_viz(dataset_id: Optional[str]) -> Dict[str, Any]:
    df = get_dataframe(dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found.")
    return get_cached_viz_for_df(dataset_id, df)


@router.get("/all")
def get_all_visualizations(dataset_id: Optional[str] = None) -> Dict[str, Any]:
    return _get_cached_viz(dataset_id)


@router.get("/{category}")
def get_category_visualizations(category: str, dataset_id: Optional[str] = None) -> Dict[str, Any]:
    all_viz = _get_cached_viz(dataset_id)
    key = category.lower().strip()
    if key in all_viz:
        return {"category": key, "visualizations": all_viz[key]}
    raise HTTPException(status_code=404, detail=f"Category '{category}' not found. Available: basic, advanced, business, timeseries, geospatial")

