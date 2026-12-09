import asyncio
from typing import Any, Dict, List, Optional
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from lib.db import db
from lib.dataset_store import get_dataframe, store_dataframe, get_profile
from models.analytics import CleanOptions, CleanResult, DescriptiveStats, HypothesisTestResult
from services.cleaner import clean_dataframe
from services.stats_engine import compute_descriptive_stats, run_hypothesis_tests
from services.profiler import profile_dataframe

router = APIRouter(prefix="/clean", tags=["cleaning"])


class CleanRequest(BaseModel):
    dataset_id: Optional[str] = None
    options: CleanOptions


@router.post("/", response_model=CleanResult)
async def run_clean(req: CleanRequest) -> CleanResult:
    df = get_dataframe(req.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found. Please upload or choose a sample dataset first.")

    target_id = req.dataset_id or "latest"
    old_prof = get_profile(target_id) or {}
    base_name = str(old_prof.get("name", "Dataset"))
    cleaned_name = base_name if base_name.startswith("Cleaned - ") else f"Cleaned - {base_name}"
    file_type = str(old_prof.get("file_type", "CSV"))

    def _clean_and_profile():
        cleaned_df, result = clean_dataframe(df, req.options)
        new_prof = profile_dataframe(cleaned_df, cleaned_name, "DataPilot Cleaner", file_type)
        return cleaned_df, result, new_prof

    cleaned_df, result, new_prof = await asyncio.to_thread(_clean_and_profile)
    store_dataframe(new_prof.id, cleaned_df, new_prof.model_dump())
    await db.dataset_profiles.insert_one(new_prof.model_dump())

    result.dataset_id = new_prof.id
    result.updated_profile = new_prof
    return result


@router.get("/stats", response_model=Dict[str, Any])
def get_statistical_suite(dataset_id: Optional[str] = None) -> Dict[str, Any]:
    df = get_dataframe(dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found.")
    
    desc_stats = compute_descriptive_stats(df)
    hyp_tests = run_hypothesis_tests(df)
    return {
        "descriptive_statistics": [s.model_dump() for s in desc_stats],
        "hypothesis_tests": [h.model_dump() for h in hyp_tests],
    }

