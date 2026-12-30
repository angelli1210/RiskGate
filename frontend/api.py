"""Thin HTTP client for the RiskGate FastAPI backend."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import requests

DEFAULT_BACKEND_URL = "http://localhost:8000"
HEALTH_TIMEOUT = 3.0
TASK_TIMEOUT = 10.0
APPROVE_TIMEOUT = 30.0
AGENT_TIMEOUT = 120.0


class ApiError(Exception):
    """Raised when the backend is unreachable, times out, or returns an error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        unreachable: bool = False,
        timed_out: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.unreachable = unreachable
        self.timed_out = timed_out


def get_backend_url() -> str:
    """Return the configured backend base URL without a trailing slash."""
    return os.environ.get("BACKEND_URL", DEFAULT_BACKEND_URL).rstrip("/")


def _extract_error_detail(response: requests.Response) -> str:
    """Pull a readable error message from a FastAPI error response."""
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict) and payload.get("detail"):
        detail = payload["detail"]
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list) and detail:
            first = detail[0]
            if isinstance(first, dict) and first.get("msg"):
                return str(first["msg"])
        return str(detail)

    text = response.text.strip()
    return text[:200] if text else f"HTTP {response.status_code}"


def _request_json(
    method: str,
    path: str,
    *,
    timeout: float,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Send one HTTP request and return the decoded JSON object."""
    base_url = get_backend_url()
    url = f"{base_url}{path}"
    try:
        response = requests.request(
            method,
            url,
            params=params,
            json=json_body,
            headers=headers,
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise ApiError(
            f"The backend did not respond within {int(timeout)} seconds.",
            unreachable=True,
            timed_out=True,
        ) from exc
    except requests.RequestException as exc:
        raise ApiError(
            f"Backend is unreachable at {base_url}.",
            unreachable=True,
        ) from exc

    if not response.ok:
        raise ApiError(
            _extract_error_detail(response),
            status_code=response.status_code,
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise ApiError(
            "Backend returned an invalid JSON response.",
            status_code=response.status_code,
        ) from exc

    if not isinstance(data, dict):
        raise ApiError(
            "Backend returned an unexpected response shape.",
            status_code=response.status_code,
        )
    return data


def get_health(timeout: float = HEALTH_TIMEOUT) -> dict[str, Any]:
    """Check backend, MongoDB, and model readiness."""
    return _request_json("GET", "/health", timeout=timeout)


def run_agent(request_text: str, timeout: float = AGENT_TIMEOUT) -> dict[str, Any]:
    """Submit a commit URL or code-review question to the agent."""
    return _request_json(
        "POST",
        "/agent",
        timeout=timeout,
        json_body={"request": request_text},
    )


def list_tasks(limit: int = 20, timeout: float = TASK_TIMEOUT) -> list[dict[str, Any]]:
    """Fetch recent tasks, newest first."""
    data = _request_json("GET", "/tasks", timeout=timeout, params={"limit": limit})
    tasks = data.get("tasks", [])
    if not isinstance(tasks, list):
        raise ApiError("Backend returned an invalid task list.")
    return tasks


def get_task(task_id: str, timeout: float = TASK_TIMEOUT) -> dict[str, Any]:
    """Fetch a single task by ID."""
    safe_id = quote(task_id, safe="")
    return _request_json("GET", f"/tasks/{safe_id}", timeout=timeout)


def submit_approval(
    task_id: str,
    decision: str,
    note: str | None = None,
    timeout: float = APPROVE_TIMEOUT,
    reviewer_token: str | None = None,
) -> dict[str, Any]:
    """Approve or reject a pending GitHub issue proposal."""
    clean_note = note.strip() if isinstance(note, str) and note.strip() else None
    headers = {"X-Reviewer-Token": reviewer_token} if reviewer_token else None
    return _request_json(
        "POST",
        "/approve",
        timeout=timeout,
        json_body={
            "task_id": task_id,
            "decision": decision,
            "note": clean_note,
        },
        headers=headers,
    )
