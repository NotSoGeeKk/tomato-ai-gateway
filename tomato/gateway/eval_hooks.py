"""Grader test hooks. Paths and shapes are fixed by the brief; enabled by ENABLE_EVAL_HOOKS."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from tomato.config import get_settings
from tomato.providers import provider_names
from tomato.teams import create_team_with_key

router = APIRouter(prefix="/api/eval")


def _require_enabled() -> None:
    if not get_settings().enable_eval_hooks:
        raise HTTPException(status_code=404, detail="Not Found")


class EvalTeamIn(BaseModel):
    rpm: int | None = Field(default=None, gt=0)
    budget_inr: float | None = Field(default=None, ge=0)
    blocked_topics: list[str] | None = None


@router.post("/team")
async def create_eval_team(body: EvalTeamIn | None = None) -> dict:
    _require_enabled()
    body = body or EvalTeamIn()
    created = await create_team_with_key(
        rpm=body.rpm,
        budget_inr=body.budget_inr,
        blocked_topics=body.blocked_topics,
    )
    return {"api_key": created.api_key, "team_id": created.team_id}


@router.get("/providers")
async def list_providers() -> dict:
    _require_enabled()
    return {"providers": provider_names()}
