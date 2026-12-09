import threading
from typing import Any, Callable, Dict, Optional
import pandas as pd

# In-memory dataframe storage keyed by dataset id (bounded for low-memory deployments)
_DATAFRAMES: Dict[str, pd.DataFrame] = {}
_PROFILES: Dict[str, Dict[str, Any]] = {}
_LATEST_DATASET_ID: Optional[str] = None
_MAX_STORED_DATASETS = 6
_SEED_LOCK = threading.Lock()
_DEFAULT_LOADER: Optional[Callable[[], None]] = None
_PREWARM_HOOK: Optional[Callable[[str, pd.DataFrame, Dict[str, Any]], None]] = None


def register_default_loader(loader: Callable[[], None]) -> None:
    global _DEFAULT_LOADER
    _DEFAULT_LOADER = loader


def register_prewarm_hook(hook: Callable[[str, pd.DataFrame, Dict[str, Any]], None]) -> None:
    global _PREWARM_HOOK
    _PREWARM_HOOK = hook


def _ensure_default_loaded(dataset_id: Optional[str]) -> None:
    if (dataset_id in (None, "preview-healthcare-cohort")) and "preview-healthcare-cohort" not in _DATAFRAMES:
        if _DEFAULT_LOADER is not None:
            with _SEED_LOCK:
                if "preview-healthcare-cohort" not in _DATAFRAMES:
                    _DEFAULT_LOADER()


def store_dataframe(dataset_id: str, df: pd.DataFrame, profile_dict: Dict[str, Any]) -> None:
    global _LATEST_DATASET_ID
    if dataset_id in _DATAFRAMES:
        del _DATAFRAMES[dataset_id]
        _PROFILES.pop(dataset_id, None)
    while len(_DATAFRAMES) >= _MAX_STORED_DATASETS:
        evict_key = next(
            (k for k in _DATAFRAMES.keys() if k != "preview-healthcare-cohort"),
            next(iter(_DATAFRAMES.keys())),
        )
        _DATAFRAMES.pop(evict_key, None)
        _PROFILES.pop(evict_key, None)
    _DATAFRAMES[dataset_id] = df.copy()
    _PROFILES[dataset_id] = profile_dict
    _LATEST_DATASET_ID = dataset_id
    if _PREWARM_HOOK is not None:
        _PREWARM_HOOK(dataset_id, _DATAFRAMES[dataset_id], profile_dict)


def get_dataframe(dataset_id: Optional[str] = None) -> Optional[pd.DataFrame]:
    _ensure_default_loaded(dataset_id)
    if dataset_id and dataset_id in _DATAFRAMES:
        return _DATAFRAMES[dataset_id]
    if _LATEST_DATASET_ID and _LATEST_DATASET_ID in _DATAFRAMES:
        return _DATAFRAMES[_LATEST_DATASET_ID]
    if _DATAFRAMES:
        return next(iter(_DATAFRAMES.values()))
    return None


def get_profile(dataset_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    _ensure_default_loaded(dataset_id)
    if dataset_id and dataset_id in _PROFILES:
        return _PROFILES[dataset_id]
    if _LATEST_DATASET_ID and _LATEST_DATASET_ID in _PROFILES:
        return _PROFILES[_LATEST_DATASET_ID]
    if _PROFILES:
        return next(iter(_PROFILES.values()))
    return None

