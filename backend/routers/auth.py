import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from lib.db import db
from services.auth_service import (
    clear_session_cookie,
    create_session_token,
    default_model_for_provider,
    detect_provider_from_key,
    encrypt_api_key,
    get_session_user_id,
    hash_password,
    public_user_view,
    set_session_cookie,
    validate_email_and_password,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["auth"])


class SignUpPayload(BaseModel):
    name: Optional[str] = None
    email: str
    password: str
    api_key: Optional[str] = None
    api_provider: str = "auto"
    api_model: Optional[str] = None
    custom_base_url: Optional[str] = None


class LoginPayload(BaseModel):
    email: str
    password: str
    api_key: Optional[str] = None
    api_provider: str = "auto"
    api_model: Optional[str] = None
    custom_base_url: Optional[str] = None


class UpdateApiKeyPayload(BaseModel):
    api_key: Optional[str] = None
    api_provider: str = "auto"
    api_model: Optional[str] = None
    custom_base_url: Optional[str] = None


@router.post("/signup")
async def signup_account(payload: SignUpPayload, response: Response) -> Dict[str, Any]:
    email = validate_email_and_password(payload.email, payload.password)
    existing = await db.users.find_one({"email": email})
    if existing:
        raise HTTPException(status_code=409, detail="An account with this email already exists. Please sign in.")

    raw_key = (payload.api_key or "").strip()
    provider = detect_provider_from_key(raw_key, payload.api_provider) if raw_key else (
        payload.api_provider if payload.api_provider != "auto" else "auto"
    )
    model = (payload.api_model or "").strip() or (
        default_model_for_provider(provider) if provider != "auto" else ""
    )

    user_doc: Dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "name": (payload.name or "").strip() or email.split("@")[0],
        "email": email,
        "password_hash": hash_password(payload.password),
        "api_key_encrypted": encrypt_api_key(raw_key) if raw_key else "",
        "api_provider": provider,
        "api_model": model,
        "custom_base_url": (payload.custom_base_url or "").strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    await db.users.insert_one(user_doc)

    token = create_session_token(user_doc["id"], email)
    set_session_cookie(response, token)
    return public_user_view(user_doc)


@router.post("/login")
async def login_account(payload: LoginPayload, response: Response) -> Dict[str, Any]:
    email = validate_email_and_password(payload.email, payload.password)
    user_doc = await db.users.find_one({"email": email})
    if not user_doc or not verify_password(payload.password, user_doc.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    # Optional manual API key entered during login updates/links the account key automatically
    manual_key = (payload.api_key or "").strip()
    if manual_key:
        provider = detect_provider_from_key(manual_key, payload.api_provider)
        model = (payload.api_model or "").strip() or default_model_for_provider(provider)
        updates = {
            "api_key_encrypted": encrypt_api_key(manual_key),
            "api_provider": provider,
            "api_model": model,
            "custom_base_url": (payload.custom_base_url or "").strip() or user_doc.get("custom_base_url", ""),
        }
        await db.users.update_one({"id": user_doc["id"]}, {"$set": updates})
        user_doc.update(updates)

    token = create_session_token(user_doc["id"], email)
    set_session_cookie(response, token)
    return public_user_view(user_doc)


@router.post("/logout")
async def logout_account(response: Response) -> Dict[str, Any]:
    clear_session_cookie(response)
    return {"authenticated": False}


@router.get("/me")
async def get_current_account(request: Request) -> Dict[str, Any]:
    user_id = get_session_user_id(request)
    if not user_id:
        return {"authenticated": False, "has_api_key": False}
    user_doc = await db.users.find_one({"id": user_id})
    if not user_doc:
        return {"authenticated": False, "has_api_key": False}
    return public_user_view(user_doc)


@router.put("/api-key")
async def update_account_api_key(payload: UpdateApiKeyPayload, request: Request) -> Dict[str, Any]:
    user_id = get_session_user_id(request)
    if not user_id:
        raise HTTPException(status_code=401, detail="Please sign in to save an API key to your account.")

    user_doc = await db.users.find_one({"id": user_id})
    if not user_doc:
        raise HTTPException(status_code=401, detail="Account session expired. Please sign in again.")

    raw_key = (payload.api_key or "").strip()
    if raw_key:
        provider = detect_provider_from_key(raw_key, payload.api_provider)
        model = (payload.api_model or "").strip() or default_model_for_provider(provider)
        updates = {
            "api_key_encrypted": encrypt_api_key(raw_key),
            "api_provider": provider,
            "api_model": model,
            "custom_base_url": (payload.custom_base_url or "").strip(),
        }
    else:
        updates = {
            "api_key_encrypted": "",
            "api_provider": "auto",
            "api_model": "",
            "custom_base_url": "",
        }
    await db.users.update_one({"id": user_id}, {"$set": updates})
    user_doc.update(updates)
    return public_user_view(user_doc)


@router.delete("/api-key")
async def delete_account_api_key(request: Request) -> Dict[str, Any]:
    user_id = get_session_user_id(request)
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    user_doc = await db.users.find_one({"id": user_id})
    if not user_doc:
        raise HTTPException(status_code=401, detail="Account not found.")
    updates = {"api_key_encrypted": "", "api_provider": "auto", "api_model": "", "custom_base_url": ""}
    await db.users.update_one({"id": user_id}, {"$set": updates})
    user_doc.update(updates)
    return public_user_view(user_doc)
