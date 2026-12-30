"""FastAPI router for /agent, /tasks, and /approve endpoints."""

from __future__ import annotations

import hmac
import os
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

import agent
import ask_api
import tasks

router = APIRouter(tags=["agent"])


class AgentRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    request: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="GitHub commit link, code-review question, or both.",
    )


class ApproveRequest(BaseModel):
    task_id: str = Field(..., min_length=1)
    decision: Literal["approve", "reject"]
    note: str | None = Field(default=None, max_length=1000)


class JudgeOut(BaseModel):
    probability: float
    reason: str


class GateOut(BaseModel):
    zone: Literal["high", "gray", "low"]
    decision: Literal["auto", "needs_approval"]
    decided_by: Literal["rule", "llm_judge", "fallback_rule"]
    judge: JudgeOut | None = None


class ProposedActionOut(BaseModel):
    type: Literal["create_github_issue"]
    repo: str | None
    title: str
    body: str


class ActionOut(BaseModel):
    type: Literal["save_report", "create_github_issue"]
    status: Literal["done", "skipped", "failed"]
    detail: str
    url: str | None = None


class ApprovalOut(BaseModel):
    decision: Literal["approve", "reject"]
    note: str | None = None
    decided_at: str


class StepOut(BaseModel):
    name: str
    tool: str | None = None
    summary: str
    ms: int


class TaskOut(BaseModel):
    task_id: str
    created_at: str
    request: str
    route: Literal["commit", "question", "commit_and_question", "unsupported"]
    status: Literal["completed", "awaiting_approval", "creating", "rejected", "failed"]
    mode: Literal["llm", "fallback"]
    answer: str
    prediction: dict[str, Any] | None = None
    passages: list[ask_api.PassageOut] = Field(default_factory=list)
    citations: list[ask_api.CitationOut] = Field(default_factory=list)
    gate: GateOut | None = None
    proposed_action: ProposedActionOut | None = None
    actions: list[ActionOut] = Field(default_factory=list)
    approval: ApprovalOut | None = None
    steps: list[StepOut] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TaskListOut(BaseModel):
    tasks: list[TaskOut]


# Plain `def` endpoints run in FastAPI's thread pool so POST /agent can call POST /predict over HTTP.
@router.post("/agent", response_model=TaskOut, summary="Run the RiskGate review agent")
def run_agent_endpoint(body: AgentRequest) -> TaskOut:
    task = agent.run_agent(body.request)
    return TaskOut(**task)


# GET /tasks and GET /tasks/{task_id} stay readable without auth because ports are published on 127.0.0.1 only.
@router.get("/tasks", response_model=TaskListOut, summary="List recent tasks newest first")
def list_tasks_endpoint(limit: int = Query(default=20, ge=1, le=100)) -> TaskListOut:
    try:
        items = tasks.list_tasks(limit=limit)
    except tasks.TaskStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return TaskListOut(tasks=[TaskOut(**item) for item in items])


@router.get("/tasks/{task_id}", response_model=TaskOut, summary="Get a task by ID")
def get_task_endpoint(task_id: str) -> TaskOut:
    try:
        item = tasks.get_task(task_id)
    except tasks.TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except tasks.TaskStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return TaskOut(**item)


def _verify_reviewer_token(x_reviewer_token: str | None) -> None:
    """Require X-Reviewer-Token when REVIEWER_TOKEN is set; refuse when GITHUB_TOKEN is set without it."""
    reviewer_token = os.getenv("REVIEWER_TOKEN", "").strip()
    github_token = os.getenv("GITHUB_TOKEN", "").strip()
    if reviewer_token:
        provided = x_reviewer_token or ""
        if not hmac.compare_digest(provided.encode("utf-8"), reviewer_token.encode("utf-8")):
            raise HTTPException(status_code=403, detail="Invalid or missing reviewer token.")
        return
    if github_token:
        raise HTTPException(
            status_code=403,
            detail="Set REVIEWER_TOKEN before approving when GITHUB_TOKEN is configured.",
        )


@router.post(
    "/approve",
    response_model=TaskOut,
    summary="Approve or reject a proposed GitHub issue action",
    responses={
        403: {"description": "Invalid/missing reviewer token or REVIEWER_TOKEN not configured"},
        404: {"description": "Task not found"},
        409: {"description": "Task is not awaiting approval"},
        503: {"description": "MongoDB task store unavailable"},
    },
)
def approve_endpoint(
    body: ApproveRequest,
    x_reviewer_token: str | None = Header(default=None, alias="X-Reviewer-Token"),
) -> TaskOut:
    _verify_reviewer_token(x_reviewer_token)
    try:
        updated = tasks.process_approval(body.task_id, body.decision, body.note)
    except tasks.TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except tasks.TaskConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except tasks.TaskStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return TaskOut(**updated)
