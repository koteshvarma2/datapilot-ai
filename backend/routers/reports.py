import json
import re
from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException, Response
import pandas as pd

from lib.dataset_store import get_dataframe, get_profile
from routers.automl import get_cached_automl_run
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
from services.viz_engine import generate_all_visualizations
from services.xai_engine import compute_xai_explanations

router = APIRouter(prefix="/reports", tags=["reports"])


def _safe_filename(name: Any) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "dataset")[:30]).strip("._-") or "dataset"


def _assemble_complete_results(
    dataset_id: Optional[str],
) -> Dict[str, Any]:
    profile = get_profile(dataset_id)
    df = get_dataframe(dataset_id)
    if profile is None or df is None:
        raise HTTPException(status_code=404, detail="No active dataset available for report generation.")

    target_col = profile.get("suggested_target")

    # 1. Descriptive Statistics & Hypothesis Testing
    descriptive_statistics = [s.model_dump() for s in compute_descriptive_stats(df)]
    hypothesis_tests = [h.model_dump() for h in run_hypothesis_tests(df)]

    # 2. Visualization Suite (Summary + Full Computed Chart Results)
    viz_summary: Dict[str, Any] = {}
    all_viz: Dict[str, Any] = {}
    try:
        all_viz = generate_all_visualizations(df)
        for cat in ("basic", "advanced", "business", "timeseries", "geospatial"):
            cat_dict = all_viz.get(cat, {})
            if isinstance(cat_dict, dict):
                titles = [
                    str(v.get("title", k)) if isinstance(v, dict) else str(k)
                    for k, v in cat_dict.items()
                ]
                viz_summary[cat] = {"count": len(cat_dict), "titles": titles}
    except Exception:
        viz_summary = {}
        all_viz = {}

    # 3. AutoML Tournament Leaderboard
    automl_data: Optional[Dict[str, Any]] = None
    cached_run = get_cached_automl_run(dataset_id)
    if cached_run:
        automl_data = cached_run.model_dump()
    else:
        try:
            automl_data = run_automl_pipeline(df, target_col).model_dump()
        except Exception:
            automl_data = None

    # 4. Explainable AI (SHAP, Permutation, LIME, PDP/ICE)
    explainable_ai: Dict[str, Any] = {}
    try:
        explainable_ai = compute_xai_explanations(df, target_col)
    except Exception:
        explainable_ai = {}

    # 5. PyTorch Tabular Deep Learning Suite & All 8 Strategic Business Insights
    ds_key = dataset_id or str(profile.get("id") or "active-dataset")
    deep_learning: Dict[str, Any] = {}
    try:
        deep_learning = get_cached_tabular_dl(ds_key) or run_tabular_deep_learning(
            df, dataset_id=ds_key, target_col=target_col
        )
    except Exception:
        deep_learning = {}
    insights = [i.model_dump() for i in generate_business_insights(df, target_col)]

    # 6. MLOps Drift, Stream & Deployment State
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

    return {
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


@router.get("/pdf")
async def download_pdf_report(dataset_id: Optional[str] = None):
    results = _assemble_complete_results(dataset_id)
    profile = results["profile"]
    automl_data = results["automl_data"]
    insights = results["insights"]

    pdf_bytes = generate_enterprise_pdf_report(
        profile,
        automl_data,
        insights,
        full_results=results,
    )

    safe_name = _safe_filename(profile.get("name"))
    filename = f"DataPilot_Complete_Results_{safe_name}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/json")
async def download_json_report(dataset_id: Optional[str] = None):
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
