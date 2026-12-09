from concurrent.futures import ThreadPoolExecutor
import json
import re
import threading
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Response
import pandas as pd

from lib.dataset_store import get_dataframe, get_profile
from routers.automl import cache_automl_run, get_cached_automl_run
from routers.explainability import get_cached_xai_for_df
from routers.visualizations import get_cached_viz_for_df
from services.automl_engine import run_automl_pipeline
from services.copilot_engine import generate_business_insights
from services.deep_learning import get_cached_tabular_dl, run_tabular_deep_learning
from services.mlops_engine import (
    get_all_deployments,
    get_realtime_stream_status,
    monitor_data_drift,
)
from services.pdf_generator import generate_enterprise_pdf_report
from services.profiler import clean_val
from services.stats_engine import compute_descriptive_stats, run_hypothesis_tests

router = APIRouter(prefix="/reports", tags=["reports"])

_REPORT_CACHE: Dict[str, Dict[str, Any]] = {}
_PDF_CACHE: Dict[str, bytes] = {}
_REPORT_LOCK = threading.Lock()
_DATASET_LOCKS: Dict[str, threading.Lock] = {}
_MAX_CACHED_REPORTS = 4


def _get_dataset_lock(ds_key: str) -> threading.Lock:
    with _REPORT_LOCK:
        lock = _DATASET_LOCKS.get(ds_key)
        if lock is None:
            lock = threading.Lock()
            _DATASET_LOCKS[ds_key] = lock
        return lock


def _safe_filename(name: Any) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "dataset")[:30]).strip("._-") or "dataset"


def _assemble_complete_results(
    dataset_id: Optional[str],
) -> Dict[str, Any]:
    profile = get_profile(dataset_id)
    df = get_dataframe(dataset_id)
    if profile is None or df is None:
        raise HTTPException(status_code=404, detail="No active dataset available for report generation.")

    ds_key = str(dataset_id or profile.get("id") or "active-dataset")
    with _REPORT_LOCK:
        cached_results = _REPORT_CACHE.get(ds_key)
    if cached_results is not None:
        return cached_results

    ds_lock = _get_dataset_lock(ds_key)
    with ds_lock:
        with _REPORT_LOCK:
            cached_results = _REPORT_CACHE.get(ds_key)
        if cached_results is not None:
            return cached_results

        target_col = profile.get("suggested_target")

        def _compute_stats() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
            return (
                [s.model_dump() for s in compute_descriptive_stats(df)],
                [h.model_dump() for h in run_hypothesis_tests(df)],
            )

        def _compute_viz() -> tuple[Dict[str, Any], Dict[str, Any]]:
            v_sum: Dict[str, Any] = {}
            v_all: Dict[str, Any] = {}
            try:
                v_all = get_cached_viz_for_df(ds_key, df)
                for cat in ("basic", "advanced", "business", "timeseries", "geospatial"):
                    cat_dict = v_all.get(cat, {})
                    if isinstance(cat_dict, dict):
                        titles = [
                            str(v.get("title", k)) if isinstance(v, dict) else str(k)
                            for k, v in cat_dict.items()
                        ]
                        v_sum[cat] = {"count": len(cat_dict), "titles": titles}
            except Exception:
                return {}, {}
            return v_sum, v_all

        def _compute_automl() -> Optional[Dict[str, Any]]:
            cached_run = get_cached_automl_run(ds_key)
            if cached_run:
                return cached_run.model_dump()
            try:
                run_res = run_automl_pipeline(df, target_col)
                cache_automl_run(ds_key, run_res)
                return run_res.model_dump()
            except Exception:
                return None

        def _compute_xai() -> Dict[str, Any]:
            try:
                return get_cached_xai_for_df(ds_key, df, target_col)
            except Exception:
                return {}

        def _compute_dl() -> Dict[str, Any]:
            try:
                return get_cached_tabular_dl(ds_key) or run_tabular_deep_learning(
                    df, dataset_id=ds_key, target_col=target_col
                )
            except Exception:
                return {}

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_stats = pool.submit(_compute_stats)
            f_viz = pool.submit(_compute_viz)
            f_automl = pool.submit(_compute_automl)
            f_xai = pool.submit(_compute_xai)
            f_dl = pool.submit(_compute_dl)

            descriptive_statistics, hypothesis_tests = f_stats.result()
            viz_summary, all_viz = f_viz.result()
            automl_data = f_automl.result()
            explainable_ai = f_xai.result()
            deep_learning = f_dl.result()

        insights = [i.model_dump() for i in generate_business_insights(df, target_col)]
        drift_report = monitor_data_drift(df).model_dump()
        stream_status = get_realtime_stream_status().model_dump()
        deployments = [d.model_dump() for d in get_all_deployments()]

        total_rows = len(df)
        first_5 = [
            {"_row_num": idx + 1, **{str(k): clean_val(v) for k, v in row.items()}}
            for idx, row in enumerate(df.head(5).to_dict(orient="records"))
        ]
        tail_start = max(5, total_rows - 5)
        last_5 = (
            [
                {"_row_num": tail_start + idx + 1, **{str(k): clean_val(v) for k, v in row.items()}}
                for idx, row in enumerate(df.iloc[tail_start:].to_dict(orient="records"))
            ]
            if total_rows > 5
            else []
        )

        assembled = {
            "generated_at": pd.Timestamp.now().isoformat(),
            "profile": profile,
            "preview_first_5": first_5,
            "preview_last_5": last_5,
            "descriptive_statistics": descriptive_statistics,
            "hypothesis_tests": hypothesis_tests,
            "visualizations_summary": viz_summary,
            "visualizations_data": all_viz,
            "automl_data": automl_data,
            "explainable_ai": explainable_ai,
            "deep_learning": deep_learning,
            "insights": insights,
            "mlops": {
                "drift_report": drift_report,
                "stream_status": stream_status,
                "deployments": deployments,
            },
        }
        with _REPORT_LOCK:
            while len(_REPORT_CACHE) >= _MAX_CACHED_REPORTS:
                _REPORT_CACHE.pop(next(iter(_REPORT_CACHE)), None)
            _REPORT_CACHE[ds_key] = assembled
        return assembled


def _get_or_build_pdf(dataset_id: Optional[str]) -> tuple[bytes, Dict[str, Any]]:
    results = _assemble_complete_results(dataset_id)
    profile = results["profile"]
    ds_key = str(dataset_id or profile.get("id") or "active-dataset")

    with _REPORT_LOCK:
        cached_pdf = _PDF_CACHE.get(ds_key)
    if cached_pdf is not None:
        return cached_pdf, profile

    pdf_lock = _get_dataset_lock(f"pdf::{ds_key}")
    with pdf_lock:
        with _REPORT_LOCK:
            cached_pdf = _PDF_CACHE.get(ds_key)
        if cached_pdf is not None:
            return cached_pdf, profile

        pdf_bytes = generate_enterprise_pdf_report(
            profile,
            results["automl_data"],
            results["insights"],
            full_results=results,
        )
        with _REPORT_LOCK:
            while len(_PDF_CACHE) >= _MAX_CACHED_REPORTS:
                _PDF_CACHE.pop(next(iter(_PDF_CACHE)), None)
            _PDF_CACHE[ds_key] = pdf_bytes
        return pdf_bytes, profile


@router.post("/prepare")
def prepare_reports(dataset_id: Optional[str] = None) -> Dict[str, Any]:
    """Pre-computes and caches the complete results & PDF report off the event loop."""
    pdf_bytes, profile = _get_or_build_pdf(dataset_id)
    return {
        "status": "ready",
        "dataset_id": profile.get("id"),
        "pdf_bytes": len(pdf_bytes),
    }


@router.get("/pdf")
def download_pdf_report(dataset_id: Optional[str] = None):
    pdf_bytes, profile = _get_or_build_pdf(dataset_id)

    safe_name = _safe_filename(profile.get("name"))
    filename = f"DataPilot_Complete_Results_{safe_name}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/json")
def download_json_report(dataset_id: Optional[str] = None):
    results = _assemble_complete_results(dataset_id)
    profile = results["profile"]

    ordered_export = {
        "report_title": "DataPilot AI - Complete One-by-One Results Export",
        "generated_at": results["generated_at"],
        "1_dataset_profile": {
            k: v
            for k, v in profile.items()
            if k not in ("column_profiles", "preview")
        },
        "2_column_schema": profile.get("column_profiles", []),
        "3_data_preview": {
            "first_5": results.get("preview_first_5", []),
            "last_5": results.get("preview_last_5", []),
        },
        "4_descriptive_statistics": results["descriptive_statistics"],
        "5_hypothesis_tests_and_correlations": {
            "hypothesis_tests": results["hypothesis_tests"],
            "correlation_columns": profile.get("correlation_columns", []),
            "pearson_matrix": profile.get("pearson_matrix", []),
            "spearman_matrix": profile.get("spearman_matrix", []),
            "kendall_matrix": profile.get("kendall_matrix", []),
        },
        "6_visualizations_summary": results["visualizations_summary"],
        "7_automl_results": results["automl_data"],
        "8_explainable_ai": results["explainable_ai"],
        "9_deep_learning_and_insights": {
            "deep_learning": results["deep_learning"],
            "business_insights": results["insights"],
        },
        "10_mlops_and_monitoring": results["mlops"],
    }

    safe_name = _safe_filename(profile.get("name"))
    filename = f"DataPilot_Complete_Results_{safe_name}.json"
    return Response(
        content=json.dumps(ordered_export, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
