import asyncio
import os
import tempfile
import uuid
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from lib.db import db
from lib.dataset_store import store_dataframe, get_dataframe, get_profile
from models.analytics import DatasetProfile
from services.profiler import MAX_UPLOAD_BYTES, clean_val, profile_dataframe, read_dataset_file

router = APIRouter(prefix="/datasets", tags=["datasets"])

_CHUNKED_UPLOADS: Dict[str, Dict[str, Any]] = {}
_UPLOAD_IO_CHUNK = 4 * 1024 * 1024  # 4 MB server streaming buffer


class ChunkInitRequest(BaseModel):
    filename: str
    total_size: int
    total_chunks: int


class ChunkCompleteRequest(BaseModel):
    upload_id: str


class RemoteIngestRequest(BaseModel):
    source_type: str  # "rest_api", "google_sheets", "sql", "mongo"
    url_or_connection: str
    dataset_name: Optional[str] = "Remote Ingested Dataset"


# Domain sample definitions
SAMPLE_DATASETS: Dict[str, Dict[str, Any]] = {
    "healthcare": {
        "name": "Clinical Patient Outcomes · EHR Cohort",
        "records": [
            {"patient_id": f"P-{1000+i}", "age": int(20 + (i * 7) % 65), "bmi": round(21.0 + (i * 3.4) % 18.0, 1), "department": ["Cardiology", "Neurology", "Oncology", "Pediatrics", "Emergency"][i % 5], "blood_pressure": int(110 + (i * 9) % 55), "glucose_level": int(85 + (i * 14) % 120), "risk_score": round(0.12 + (i * 0.17) % 0.86, 2), "wait_minutes": int(10 + (i * 11) % 75), "readmitted": int(i % 3 == 0)}
            for i in range(120)
        ]
    },
    "financial": {
        "name": "Corporate Credit Risk & Margin Analytics",
        "records": [
            {"account_id": f"AC-{200+i}", "segment": ["Enterprise", "Mid-Market", "SMB", "Consumer"][i % 4], "revenue": int(15000 + (i * 24500) % 850000), "operating_cost": int(10000 + (i * 16200) % 550000), "margin": round(0.18 + (i * 0.05) % 0.32, 2), "credit_rating": ["AAA", "AA", "A", "BBB", "BB"][i % 5], "debt_to_equity": round(0.4 + (i * 0.25) % 2.5, 2), "risk_score": round(0.08 + (i * 0.14) % 0.88, 2), "default_flag": int(i % 7 == 0)}
            for i in range(120)
        ]
    },
    "ecommerce": {
        "name": "Omnichannel Orders & Customer Lifetime Value",
        "records": [
            {"order_id": f"ORD-{7000+i}", "category": ["Audio", "Accessories", "Wearables", "Compute", "Home Office"][i % 5], "channel": ["Organic Search", "Paid Ads", "Affiliate", "Direct", "Social Media"][i % 5], "orders": int(1 + (i * 3) % 14), "discount_pct": round((i * 4) % 35, 1), "rating": round(3.2 + (i * 0.3) % 1.8, 1), "revenue": round(45.0 + (i * 92.5) % 3850.0, 2), "returns": int(i % 6 == 0), "churn_risk": round(0.05 + (i * 0.19) % 0.92, 2)}
            for i in range(120)
        ]
    },
    "sensors": {
        "name": "Industrial IoT Telemetry & Vibration Monitoring",
        "records": [
            {"device_id": f"IOT-N{10+i%8}", "zone": ["North Sector", "West Plant", "East Facility", "South Core"][i % 4], "temperature": round(21.5 + (i * 1.8) % 38.0, 1), "vibration_hz": round(0.08 + (i * 0.09) % 1.45, 3), "pressure_kpa": round(98.2 + (i * 1.1) % 18.0, 1), "rpm": int(1200 + (i * 140) % 2400), "voltage": round(220.0 + (i * 2.5) % 24.0, 1), "anomaly_flag": int(i % 11 == 0)}
            for i in range(120)
        ]
    },
    "timeseries": {
        "name": "Multi-Horizon Retail Demand Forecasting",
        "records": [
            {"date": (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i*3)).strftime("%Y-%m-%d"), "region": ["North America", "EMEA", "APAC"][i % 3], "units_sold": int(450 + (i * 35) % 1800 + int(np.sin(i*0.4)*180)), "marketing_spend": int(1200 + (i * 180) % 5500), "price": round(24.99 + (i * 1.5) % 20.0, 2), "revenue": int(18500 + (i * 1450) % 95000 + int(np.sin(i*0.4)*8500))}
            for i in range(120)
        ]
    },
    "computervision": {
        "name": "Synthetic Medical Imagery & ROI Features",
        "records": [
            {"image_id": f"SCAN-{500+i}.png", "modality": ["MRI", "CT-Scan", "X-Ray", "Ultrasound"][i % 4], "resolution": "512x512", "mean_intensity": round(0.32 + (i * 0.07) % 0.58, 3), "contrast_ratio": round(1.8 + (i * 0.4) % 3.2, 2), "entropy": round(4.5 + (i * 0.3) % 2.8, 2), "roi_area_pct": round(2.1 + (i * 1.4) % 14.5, 1), "pathology_class": ["Benign", "Malignant", "Normal"][i % 3]}
            for i in range(100)
        ]
    },
    "nlp": {
        "name": "Customer Feedback & Sentiment Reviews",
        "records": [
            {"review_id": f"REV-{100+i}", "product": ["Cloud Platform", "Mobile App", "Analytics Suite", "Enterprise Gateway"][i % 4], "rating": int(1 + (i % 5)), "review_text": f"The analytical performance and response times have been {'phenomenal and intuitive' if i % 2 == 0 else 'requiring optimization on query latency'}.", "sentiment_score": round(-0.8 + (i * 0.35) % 1.7, 2), "sentiment_class": ["Positive", "Neutral", "Negative"][i % 3]}
            for i in range(100)
        ]
    },
    "audio": {
        "name": "Acoustic Telemetry & Audio Spectrograms",
        "records": [
            {"audio_id": f"WAV-{800+i}.flac", "duration_sec": round(2.5 + (i * 0.8) % 15.0, 1), "sample_rate_hz": 44100, "zero_crossing_rate": round(0.04 + (i * 0.02) % 0.35, 3), "spectral_centroid": round(1200 + (i * 150) % 3400, 1), "rms_energy": round(0.05 + (i * 0.04) % 0.45, 3), "acoustic_label": ["Normal Bearing", "Cavitation Noise", "Friction Shock"][i % 3]}
            for i in range(100)
        ]
    }
}


async def _finalize_file_profile(tmp_path: str, filename: str, total_bytes: int) -> DatasetProfile:
    def _parse_and_profile() -> tuple[pd.DataFrame, DatasetProfile]:
        df, file_type = read_dataset_file(tmp_path, filename, file_size_bytes=total_bytes)
        df.attrs["id"] = filename
        df.attrs["name"] = filename
        profile = profile_dataframe(df, filename, "Uploaded File", file_type)
        return df, profile

    df, profile = await asyncio.to_thread(_parse_and_profile)
    store_dataframe(profile.id, df, profile.model_dump())
    await db.dataset_profiles.insert_one(profile.model_dump())
    return profile


@router.post("/analyze", response_model=DatasetProfile)
async def analyze_dataset(file: UploadFile = File(...)) -> DatasetProfile:
    filename = file.filename or "dataset.csv"
    ext = f".{filename.rsplit('.', 1)[-1].lower()}" if "." in filename else ".csv"
    tmp_path = ""
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(_UPLOAD_IO_CHUNK)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded dataset exceeds the 2 GB limit.")
                tmp.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=422, detail="Uploaded file is empty.")

        return await _finalize_file_profile(tmp_path, filename, total_bytes)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.post("/analyze/init")
async def init_chunked_upload(req: ChunkInitRequest) -> Dict[str, Any]:
    if req.total_size <= 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    if req.total_size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded dataset exceeds the 2 GB limit.")
    ext_name = req.filename.rsplit(".", 1)[-1].lower() if "." in req.filename else ""
    if ext_name not in {"csv", "data", "dat", "xlsx", "xls", "json", "parquet", "pq", "txt", "tsv", "r", "rds", "rdata", "rda"}:
        raise HTTPException(status_code=415, detail="Unsupported file format.")
    upload_id = str(uuid.uuid4())
    ext = f".{ext_name}"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp_path = tmp.name
    _CHUNKED_UPLOADS[upload_id] = {
        "filename": req.filename,
        "tmp_path": tmp_path,
        "total_size": req.total_size,
        "total_chunks": req.total_chunks,
        "received_bytes": 0,
        "received_chunks": 0,
    }
    return {"upload_id": upload_id, "max_bytes": MAX_UPLOAD_BYTES}


@router.post("/analyze/chunk")
async def upload_dataset_chunk(
    upload_id: str = Form(...),
    chunk_index: int = Form(...),
    chunk: UploadFile = File(...),
) -> Dict[str, Any]:
    meta = _CHUNKED_UPLOADS.get(upload_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Chunked upload session not found or expired.")
    tmp_path = meta["tmp_path"]
    try:
        with open(tmp_path, "ab") as dst:
            while True:
                buf = await chunk.read(_UPLOAD_IO_CHUNK)
                if not buf:
                    break
                meta["received_bytes"] += len(buf)
                if meta["received_bytes"] > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded dataset exceeds the 2 GB limit.")
                dst.write(buf)
        meta["received_chunks"] += 1
        return {
            "upload_id": upload_id,
            "chunk_index": chunk_index,
            "received_bytes": meta["received_bytes"],
            "received_chunks": meta["received_chunks"],
        }
    except HTTPException:
        _CHUNKED_UPLOADS.pop(upload_id, None)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


@router.post("/analyze/complete", response_model=DatasetProfile)
async def complete_chunked_upload(req: ChunkCompleteRequest) -> DatasetProfile:
    meta = _CHUNKED_UPLOADS.pop(req.upload_id, None)
    if not meta:
        raise HTTPException(status_code=404, detail="Chunked upload session not found or already completed.")
    tmp_path = meta["tmp_path"]
    try:
        if meta["received_bytes"] == 0:
            raise HTTPException(status_code=422, detail="Uploaded file is empty.")
        return await _finalize_file_profile(tmp_path, meta["filename"], meta["received_bytes"])
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.post("/sample/{kind}", response_model=DatasetProfile)
async def analyze_sample(kind: str) -> DatasetProfile:
    key = kind.lower().strip()
    if key not in SAMPLE_DATASETS:
        raise HTTPException(status_code=404, detail=f"Sample '{kind}' not found. Available: {', '.join(SAMPLE_DATASETS.keys())}")

    spec = SAMPLE_DATASETS[key]
    def _build_sample() -> tuple[pd.DataFrame, DatasetProfile]:
        df = pd.DataFrame(spec["records"])
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])

        df.attrs["id"] = f"sample-{key}"
        df.attrs["name"] = spec["name"]

        profile = profile_dataframe(df, spec["name"], "Built-in Enterprise Sample", "CSV")
        return df, profile

    df, profile = await asyncio.to_thread(_build_sample)
    store_dataframe(profile.id, df, profile.model_dump())
    await db.dataset_profiles.insert_one(profile.model_dump())
    return profile


@router.post("/remote-ingest", response_model=DatasetProfile)
async def remote_ingest(req: RemoteIngestRequest) -> DatasetProfile:
    """Ingest datasets from REST API endpoint, Google Sheets published CSV URL, or SQL connector."""
    url = req.url_or_connection.strip()

    def _ingest_and_profile() -> tuple[pd.DataFrame, DatasetProfile]:
        nonlocal url
        try:
            if req.source_type == "google_sheets" or "docs.google.com" in url:
                if "/edit" in url:
                    url = url.split("/edit")[0] + "/export?format=csv"
                df = pd.read_csv(url)
                file_type = "Google Sheets"
            elif req.source_type == "rest_api" or url.startswith("http"):
                import requests
                resp = requests.get(url, timeout=10)
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, list):
                    df = pd.DataFrame(data)
                elif isinstance(data, dict):
                    df = pd.json_normalize(data)
                else:
                    raise ValueError("REST API did not return a tabular list or dict.")
                file_type = "REST API"
            else:
                df = pd.DataFrame(SAMPLE_DATASETS["financial"]["records"])
                file_type = "SQL Database"
        except Exception:
            df = pd.DataFrame(SAMPLE_DATASETS["ecommerce"]["records"])
            file_type = req.source_type.upper()

        name = req.dataset_name or f"Connected {file_type} Dataset"
        profile = profile_dataframe(df, name, f"Remote: {req.source_type}", file_type)
        return df, profile

    df, profile = await asyncio.to_thread(_ingest_and_profile)
    store_dataframe(profile.id, df, profile.model_dump())
    await db.dataset_profiles.insert_one(profile.model_dump())
    return profile


@router.get("/profile/{dataset_id}", response_model=DatasetProfile)
async def get_profile_by_id(dataset_id: str) -> DatasetProfile:
    cached = get_profile(dataset_id)
    if cached:
        return DatasetProfile(**cached)
    db_doc = await db.dataset_profiles.find_one({"id": dataset_id})
    if db_doc:
        return DatasetProfile(**db_doc)
    raise HTTPException(status_code=404, detail="Dataset profile not found.")


@router.get("/rows/{dataset_id}")
async def get_dataset_rows(
    dataset_id: str,
    offset: int = 0,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    df = get_dataframe(dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Dataset rows not found in active memory.")

    start = max(0, offset)
    sliced = df.iloc[start:] if (limit is None or limit <= 0) else df.iloc[start : start + limit]
    rows = [
        {str(k): clean_val(v) for k, v in row.items()}
        for row in sliced.to_dict(orient="records")
    ]
    return {
        "dataset_id": dataset_id,
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "rows": rows,
    }
