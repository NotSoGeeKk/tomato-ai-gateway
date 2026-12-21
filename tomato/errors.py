"""OpenAI-shaped errors: {"error": {"message", "type", "param", "code"}}."""

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class APIError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        type_: str,
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.code = code
        self.param = param
        self.headers = headers or {}

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }


def invalid_request(message: str, param: str | None = None) -> APIError:
    return APIError(400, message, "invalid_request_error", "invalid_request", param)


def unauthorized(message: str = "Invalid or missing API key.") -> APIError:
    return APIError(401, message, "authentication_error", "invalid_api_key")


def all_providers_failed(message: str) -> APIError:
    return APIError(503, message, "api_error", "all_providers_failed")


def rate_limited(message: str, retry_after_s: float, headers: dict[str, str]) -> APIError:
    """Per-key RPM exceeded: retrying after Retry-After will work."""
    return APIError(
        429,
        message,
        "rate_limit_error",
        "rate_limit_exceeded",
        headers={"Retry-After": str(max(1, round(retry_after_s + 0.499))), **headers},
    )


def budget_exceeded(message: str, code: str, retry_after_s: float | None) -> APIError:
    """Team budget used up. Type mirrors OpenAI's 'insufficient_quota': retrying won't help
    until the period resets (Retry-After says when; absent for lifetime budgets)."""
    headers = {"Retry-After": str(int(retry_after_s) + 1)} if retry_after_s is not None else {}
    return APIError(429, message, "insufficient_quota", code, headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def _api_error(_: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ()) if p != "body") or None
        err = invalid_request(first.get("msg", "Invalid request."), loc)
        return JSONResponse(err.body(), status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        type_ = "not_found_error" if exc.status_code == 404 else "invalid_request_error"
        err = APIError(exc.status_code, str(exc.detail), type_)
        return JSONResponse(err.body(), status_code=exc.status_code)


def content_blocked(topic: str) -> APIError:
    return APIError(
        400,
        f"Request blocked by your team's content policy: the topic '{topic}' is not allowed.",
        "invalid_request_error",
        "content_policy_violation",
    )


def schema_failed(errors: list[str]) -> APIError:
    return APIError(
        502,
        "The model's reply did not match the requested JSON schema, even after one automatic "
        "repair attempt: " + "; ".join(errors[:5]),
        "api_error",
        "json_schema_validation_failed",
    )
