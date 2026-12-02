from typing import Any, Dict, Optional
import pandas as pd

# In-memory dataframe storage keyed by dataset id
_DATAFRAMES: Dict[str, pd.DataFrame] = {}
_PROFILES: Dict[str, Dict[str, Any]] = {}
_LATEST_DATASET_ID: Optional[str] = None


def store_dataframe(dataset_id: str, df: pd.DataFrame, profile_dict: Dict[str, Any]) -> None:
    global _LATEST_DATASET_ID
    _DATAFRAMES[dataset_id] = df.copy()
    _PROFILES[dataset_id] = profile_dict
    _LATEST_DATASET_ID = dataset_id


def get_dataframe(dataset_id: Optional[str] = None) -> Optional[pd.DataFrame]:
    if dataset_id and dataset_id in _DATAFRAMES:
        return _DATAFRAMES[dataset_id]
    if _LATEST_DATASET_ID and _LATEST_DATASET_ID in _DATAFRAMES:
        return _DATAFRAMES[_LATEST_DATASET_ID]
    if _DATAFRAMES:
        return next(iter(_DATAFRAMES.values()))
    return None


def get_profile(dataset_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if dataset_id and dataset_id in _PROFILES:
        return _PROFILES[dataset_id]
    if _LATEST_DATASET_ID and _LATEST_DATASET_ID in _PROFILES:
        return _PROFILES[_LATEST_DATASET_ID]
    if _PROFILES:
        return next(iter(_PROFILES.values()))
    return None

