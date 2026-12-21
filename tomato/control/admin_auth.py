"""Admin access for the control plane: `Authorization: Bearer <ADMIN_TOKEN>` for the API,
or an HttpOnly session cookie for the UI. The cookie holds an HMAC derived from the token,
never the token itself, and rotating ADMIN_TOKEN invalidates every session."""

import hashlib
import hmac

from fastapi import Request

from tomato.config import get_settings
from tomato.errors import APIError

COOKIE = "tomato_admin"


def session_value() -> str:
    return hmac.new(
        get_settings().admin_token.encode(), b"tomato-admin-session-v1", hashlib.sha256
    ).hexdigest()


def token_ok(token: str) -> bool:
    return hmac.compare_digest(token.encode(), get_settings().admin_token.encode())


def is_admin(request: Request) -> bool:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and token and token_ok(token.strip()):
        return True
    cookie = request.cookies.get(COOKIE, "")
    return bool(cookie) and hmac.compare_digest(cookie, session_value())


def require_admin(request: Request) -> None:
    if not is_admin(request):
        raise APIError(401, "Admin token required.", "authentication_error", "unauthorized")
