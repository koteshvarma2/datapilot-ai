import os
import re
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, HTTPException
from models.analytics import (
    BusinessInsightItem,
    ChatAssistantResponse,
    ChatMessagePayload,
    CopilotKeyStatusResponse,
    RunSqlPayload,
    RunSqlResponse,
    TestApiKeyPayload,
    TestApiKeyResponse,
)
from lib.dataset_store import get_dataframe
from services.auth_service import detect_provider_from_key, mask_api_key
from services.copilot_engine import (
    answer_copilot_query_with_llm,
    execute_dataset_sql,
    generate_business_insights,
    test_copilot_api_key,
)

router = APIRouter(prefix="/copilot", tags=["copilot"])

ENV_FILE_PATH = Path(__file__).resolve().parent.parent / ".env"


def _env_var_for_provider(provider: str) -> str:
    return "APIFY_API_KEY" if (provider or "").strip().lower() == "apify" else "GEMINI_API_KEY"


def _persist_api_key_to_env(provider: str, api_key: str) -> str:
    """Persist an API key into os.environ and backend/.env for automatic reuse."""
    clean_key = re.sub(r"[\r\n]+", "", (api_key or "").strip())
    if not clean_key:
        return ""

    env_var = _env_var_for_provider(provider)
    os.environ[env_var] = clean_key

    pattern = re.compile(rf"^\s*#?\s*{re.escape(env_var)}\s*=.*$")
    existing_lines: List[str] = []
    if ENV_FILE_PATH.exists():
        existing_lines = ENV_FILE_PATH.read_text(encoding="utf-8").splitlines()

    updated_lines: List[str] = []
    replaced = False
    for line in existing_lines:
        if not replaced and pattern.match(line):
            updated_lines.append(f"{env_var}={clean_key}")
            replaced = True
        else:
            updated_lines.append(line)

    if not replaced:
        if updated_lines and updated_lines[-1].strip():
            updated_lines.append("")
        updated_lines.append(f"{env_var}={clean_key}")

    ENV_FILE_PATH.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    return env_var


def _resolve_env_key() -> tuple[str, str, str]:
    env_gemini = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if env_gemini:
        return env_gemini, "gemini", "env"
    env_apify = (os.environ.get("APIFY_API_KEY") or "").strip()
    if env_apify:
        return env_apify, "apify", "env"
    return "", "auto", "none"


@router.get("/key-status", response_model=CopilotKeyStatusResponse)
def get_copilot_key_status() -> CopilotKeyStatusResponse:
    env_key, env_provider, _ = _resolve_env_key()
    return CopilotKeyStatusResponse(
        configured=bool(env_key),
        provider=env_provider if env_key else "none",
        masked_key=mask_api_key(env_key) if env_key else None,
        env_file="backend/.env",
    )


@router.post("/save-key", response_model=CopilotKeyStatusResponse)
def save_copilot_key(payload: TestApiKeyPayload) -> CopilotKeyStatusResponse:
    clean_key = (payload.api_key or "").strip()
    if not clean_key:
        raise HTTPException(status_code=400, detail="Please enter an API key to save.")
    provider = detect_provider_from_key(clean_key, payload.api_provider or "auto")
    _persist_api_key_to_env(provider, clean_key)
    return CopilotKeyStatusResponse(
        configured=True,
        provider=provider,
        masked_key=mask_api_key(clean_key),
        env_file="backend/.env",
    )


@router.post("/test-key", response_model=TestApiKeyResponse)
async def test_api_key(payload: TestApiKeyPayload) -> TestApiKeyResponse:
    manual_key = (payload.api_key or "").strip()
    resolved_key = manual_key
    resolved_provider = payload.api_provider or "auto"
    if not resolved_key:
        env_key, env_provider, _ = _resolve_env_key()
        if env_key:
            resolved_key = env_key
            resolved_provider = env_provider
    res = await test_copilot_api_key(
        api_key=resolved_key,
        api_provider=resolved_provider,
        api_model=payload.api_model,
    )
    if res.valid and manual_key:
        _persist_api_key_to_env(res.provider, manual_key)
        res.saved_to_env = True
        res.masked_key = mask_api_key(manual_key)
    elif res.valid and resolved_key:
        res.masked_key = mask_api_key(resolved_key)
    return res


@router.post("/run-sql", response_model=RunSqlResponse)
def run_sql_on_dataset(payload: RunSqlPayload) -> RunSqlResponse:
    df = get_dataframe(payload.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found.")
    try:
        return execute_dataset_sql(df, payload.sql_query)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/chat", response_model=ChatAssistantResponse)
async def chat_with_copilot(payload: ChatMessagePayload) -> ChatAssistantResponse:
    df = get_dataframe(payload.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found.")

    manual_key = (payload.api_key or "").strip()
    resolved_key = manual_key
    resolved_provider = payload.api_provider or "auto"
    resolved_model = payload.api_model
    key_source = "manual" if resolved_key else "none"

    if not resolved_key:
        resolved_key, env_provider, env_source = _resolve_env_key()
        if resolved_key:
            resolved_provider = env_provider
            key_source = env_source

    history_dicts = [{"role": item.role, "content": item.content} for item in payload.history]

    result = await answer_copilot_query_with_llm(
        query=payload.message,
        df=df,
        api_key=resolved_key,
        api_provider=resolved_provider,
        api_model=resolved_model,
        key_source=key_source,
        history=history_dicts,
    )
    if manual_key and result.provider_used in {"gemini", "apify"}:
        _persist_api_key_to_env(result.provider_used, manual_key)
    return result


@router.get("/insights", response_model=List[BusinessInsightItem])
def get_insights(dataset_id: Optional[str] = None) -> List[BusinessInsightItem]:
    df = get_dataframe(dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="No active dataset found.")

    return generate_business_insights(df)
