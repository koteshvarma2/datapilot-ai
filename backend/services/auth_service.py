import base64
import hashlib
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import bcrypt
import jwt
from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException, Request, Response

SESSION_COOKIE_NAME = "datapilot_session"
SESSION_TTL_HOURS = 24 * 7

# Ephemeral dev fallback when AUTH_SECRET is not set in env
_EPHEMERAL_SECRET = secrets.token_urlsafe(48)


def _get_auth_secret() -> str:
    return os.environ.get("AUTH_SECRET") or os.environ.get("JWT_SECRET") or _EPHEMERAL_SECRET


def _get_fernet() -> Fernet:
    digest = hashlib.sha256(_get_auth_secret().encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def hash_password(password: str) -> str:
    pw_bytes = password.encode("utf-8")[:72]
    return bcrypt.hashpw(pw_bytes, bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8")[:72], password_hash.encode("utf-8"))
    except Exception:
        return False


def encrypt_api_key(api_key: str) -> str:
    cleaned = api_key.strip()
    if not cleaned:
        return ""
    return _get_fernet().encrypt(cleaned.encode("utf-8")).decode("utf-8")


def decrypt_api_key(token: Optional[str]) -> str:
    if not token:
        return ""
    try:
        return _get_fernet().decrypt(token.encode("utf-8")).decode("utf-8")
    except (InvalidToken, Exception):
        return ""


def mask_api_key(api_key: Optional[str]) -> Optional[str]:
    if not api_key:
        return None
    s = api_key.strip()
    if not s:
        return None
    if len(s) <= 8:
        return f"{s[:2]}••••{s[-2:]}" if len(s) >= 4 else "••••"
    return f"{s[:4]}••••••••{s[-4:]}"


def detect_provider_from_key(api_key: str, requested_provider: str = "auto") -> str:
    req = (requested_provider or "auto").strip().lower()
    if req in {"gemini", "apify"}:
        return req
    key = (api_key or "").strip()
    if key.startswith("apify_api_"):
        return "apify"
    if key.startswith("AIza"):
        return "gemini"
    return "gemini"


def default_model_for_provider(provider: str) -> str:
    p = (provider or "gemini").lower()
    if p == "apify":
        return "free_style_coder~gemini-api"
    return "gemini-2.5-flash"


def create_session_token(user_id: str, email: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "email": email,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=SESSION_TTL_HOURS)).timestamp()),
    }
    return jwt.encode(payload, _get_auth_secret(), algorithm="HS256")


def decode_session_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    try:
        return jwt.decode(token, _get_auth_secret(), algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=os.environ.get("ENVIRONMENT", "development").lower() == "production",
        max_age=SESSION_TTL_HOURS * 3600,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/", samesite="lax")


def get_session_user_id(request: Request) -> Optional[str]:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    payload = decode_session_token(token)
    if not payload:
        return None
    sub = payload.get("sub")
    return str(sub) if sub else None


def public_user_view(user_doc: Dict[str, Any]) -> Dict[str, Any]:
    plain_key = decrypt_api_key(user_doc.get("api_key_encrypted"))
    provider = user_doc.get("api_provider") or (detect_provider_from_key(plain_key) if plain_key else "auto")
    return {
        "authenticated": True,
        "user_id": user_doc["id"],
        "name": user_doc.get("name") or user_doc["email"].split("@")[0],
        "email": user_doc["email"],
        "has_api_key": bool(plain_key),
        "api_key_masked": mask_api_key(plain_key),
        "api_provider": provider,
        "api_model": user_doc.get("api_model") or default_model_for_provider(provider),
        "custom_base_url": user_doc.get("custom_base_url") or "",
    }


def validate_email_and_password(email: str, password: str) -> str:
    clean_email = (email or "").strip().lower()
    if "@" not in clean_email or "." not in clean_email.split("@", 1)[-1]:
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")
    if not password or len(password) < 6:
        raise HTTPException(status_code=422, detail="Password must be at least 6 characters.")
    return clean_email
