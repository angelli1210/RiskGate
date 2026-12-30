"""MongoDB task store and approval state machine for RiskGate.

Approval state lives in MongoDB rather than LangGraph interrupt + checkpointer:
an explicit state machine (awaiting_approval -> creating -> completed or back to
awaiting_approval on failure, or awaiting_approval -> rejected) is simpler to
explain, survives restarts, and gives an atomic find_one_and_update guard
against duplicate GitHub issues.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import logging
import os
import re
import time
from typing import Any

import httpx
from pymongo import DESCENDING, ReturnDocument
from pymongo.errors import PyMongoError

import db

logger = logging.getLogger(__name__)

COLLECTION_NAME = "tasks"
STALE_CREATING_SECONDS = 120  # Take over a stuck "creating" task after 2 minutes.
GITHUB_API_BASE = "https://api.github.com"
GITHUB_TIMEOUT_SECONDS = 15.0

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_index_created = False


class TaskNotFoundError(Exception):
    """Raised when a task_id does not exist."""


class TaskConflictError(Exception):
    """Raised when a task is not in a state that allows approval/rejection."""


class TaskStoreUnavailableError(Exception):
    """Raised when MongoDB cannot be reached for task storage."""


def utc_now_iso(now: datetime | None = None) -> str:
    """Return a fixed-width ISO-8601 UTC string so string sort matches time order."""
    dt = now if now is not None else datetime.now(timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def task_marker(task_id: str) -> str:
    """Hidden HTML comment placed in GitHub issue bodies for idempotent lookup."""
    return f"<!-- riskgate-task:{task_id} -->"


def reset() -> None:
    """Reset cached index state (useful in tests)."""
    global _index_created
    _index_created = False


def get_collection():
    """Return the MongoDB tasks collection and create the created_at index once."""
    global _index_created
    try:
        col = db._get_client()[db.DB_NAME][COLLECTION_NAME]
        if not _index_created:
            col.create_index([("created_at", DESCENDING)])
            _index_created = True
        return col
    except (PyMongoError, OSError) as exc:
        raise TaskStoreUnavailableError(f"MongoDB is unavailable ({type(exc).__name__}).") from exc


def _doc_to_task(doc: dict[str, Any]) -> dict[str, Any]:
    """Strip MongoDB internal fields (_id, _creating_at) before returning to callers."""
    clean = {k: v for k, v in doc.items() if not k.startswith("_")}
    if "task_id" not in clean and "_id" in doc:
        clean["task_id"] = str(doc["_id"])
    return clean


def save_task(task: dict[str, Any]) -> None:
    """Insert a new task using task_id as MongoDB _id."""
    try:
        col = get_collection()
        payload = copy.deepcopy(task)
        payload["_id"] = payload["task_id"]
        col.insert_one(payload)
    except TaskStoreUnavailableError:
        raise
    except (PyMongoError, OSError) as exc:
        raise TaskStoreUnavailableError(f"MongoDB save failed ({type(exc).__name__}).") from exc


def get_task(task_id: str) -> dict[str, Any]:
    """Fetch one task by task_id or raise TaskNotFoundError."""
    try:
        doc = get_collection().find_one({"_id": task_id})
    except TaskStoreUnavailableError:
        raise
    except (PyMongoError, OSError) as exc:
        raise TaskStoreUnavailableError(f"MongoDB read failed ({type(exc).__name__}).") from exc
    if doc is None:
        raise TaskNotFoundError(f"Task '{task_id}' not found.")
    return _doc_to_task(doc)


def list_tasks(limit: int = 20) -> list[dict[str, Any]]:
    """Return up to `limit` tasks ordered newest first."""
    try:
        cursor = get_collection().find({}).sort("created_at", DESCENDING).limit(limit)
        return [_doc_to_task(doc) for doc in cursor]
    except TaskStoreUnavailableError:
        raise
    except (PyMongoError, OSError) as exc:
        raise TaskStoreUnavailableError(f"MongoDB list failed ({type(exc).__name__}).") from exc


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "RiskGate-Agent",
    }


def _find_existing_issue(repo: str, task_id: str, headers: dict[str, str]) -> dict[str, Any] | None:
    """Scan recent repo issues for the hidden task marker (avoids search index lag)."""
    marker = task_marker(task_id)
    url = f"{GITHUB_API_BASE}/repos/{repo}/issues"
    resp = httpx.get(
        url,
        params={"state": "all", "per_page": 100, "sort": "created", "direction": "desc"},
        headers=headers,
        timeout=GITHUB_TIMEOUT_SECONDS,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub issue lookup failed with HTTP {resp.status_code}.")
    items = resp.json()
    if not isinstance(items, list):
        raise RuntimeError("GitHub issue lookup returned an unexpected payload.")
    for item in items:
        if not isinstance(item, dict) or "pull_request" in item:
            continue
        if marker in (item.get("body") or ""):
            return item
    return None


def _create_issue_request(repo: str, title: str, body: str, headers: dict[str, str]) -> dict[str, Any]:
    url = f"{GITHUB_API_BASE}/repos/{repo}/issues"
    resp = httpx.post(
        url,
        json={"title": title, "body": body},
        headers=headers,
        timeout=GITHUB_TIMEOUT_SECONDS,
    )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"GitHub issue creation failed with HTTP {resp.status_code}.")
    data = resp.json()
    if not isinstance(data, dict) or "number" not in data:
        raise RuntimeError("GitHub issue creation returned an unexpected payload.")
    return data


def _confirm_issue_exists(repo: str, issue_number: int, headers: dict[str, str]) -> dict[str, Any]:
    url = f"{GITHUB_API_BASE}/repos/{repo}/issues/{issue_number}"
    resp = httpx.get(url, headers=headers, timeout=GITHUB_TIMEOUT_SECONDS)
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub issue confirmation failed with HTTP {resp.status_code}.")
    data = resp.json()
    if not isinstance(data, dict):
        raise RuntimeError("GitHub issue confirmation returned an unexpected payload.")
    return data


def _create_or_recover_issue(
    repo: str,
    task_id: str,
    title: str,
    body: str,
    token: str,
    *,
    check_first: bool,
) -> tuple[str, int, bool]:
    """Create at most one GitHub issue for task_id and confirm it with a GET."""
    marker = task_marker(task_id)
    if marker not in body:
        body = f"{body.rstrip()}\n\n{marker}"

    headers = _github_headers(token)
    issue: dict[str, Any] | None = None
    recovered = False

    if check_first:
        issue = _find_existing_issue(repo, task_id, headers)
        if issue is not None:
            recovered = True

    if issue is None:
        try:
            issue = _create_issue_request(repo, title, body, headers)
        except (httpx.TimeoutException, httpx.TransportError):
            # Answer was lost: check if GitHub already created the issue before retrying.
            existing = _find_existing_issue(repo, task_id, headers)
            if existing is not None:
                issue = existing
                recovered = True
            else:
                issue = _create_issue_request(repo, title, body, headers)

    issue_number = int(issue["number"])
    confirmed = _confirm_issue_exists(repo, issue_number, headers)
    html_url = str(confirmed.get("html_url") or issue.get("html_url") or "")
    return html_url, issue_number, recovered


def _raise_missing_or_conflict(col, task_id: str) -> None:
    existing = col.find_one({"_id": task_id})
    if existing is None:
        raise TaskNotFoundError(f"Task '{task_id}' not found.")
    status = existing.get("status", "unknown")
    raise TaskConflictError(f"Task '{task_id}' is in status '{status}' and cannot be approved/rejected.")


def process_approval(task_id: str, decision: str, note: str | None = None) -> dict[str, Any]:
    """Atomically approve or reject a task awaiting approval."""
    t0 = time.perf_counter()
    now = datetime.now(timezone.utc)
    now_iso = utc_now_iso(now)
    approval_info = {"decision": decision, "note": note, "decided_at": now_iso}

    try:
        col = get_collection()
    except TaskStoreUnavailableError:
        raise
    except (PyMongoError, OSError) as exc:
        raise TaskStoreUnavailableError(f"MongoDB is unavailable ({type(exc).__name__}).") from exc

    if decision == "reject":
        skip_action = {
            "type": "create_github_issue",
            "status": "skipped",
            "detail": "Rejected by human reviewer.",
            "url": None,
        }
        reject_step = {
            "name": "approval_rejected",
            "tool": None,
            "summary": "Human reviewer rejected the proposed GitHub issue.",
            "ms": max(0, int(round((time.perf_counter() - t0) * 1000))),
        }
        try:
            updated = col.find_one_and_update(
                {"_id": task_id, "status": "awaiting_approval"},
                {
                    "$set": {"status": "rejected", "approval": approval_info},
                    "$push": {"actions": skip_action, "steps": reject_step},
                },
                return_document=ReturnDocument.AFTER,
            )
            if updated is None:
                _raise_missing_or_conflict(col, task_id)
            return _doc_to_task(updated)
        except (TaskNotFoundError, TaskConflictError, TaskStoreUnavailableError):
            raise
        except (PyMongoError, OSError) as exc:
            raise TaskStoreUnavailableError(f"MongoDB update failed ({type(exc).__name__}).") from exc

    if decision != "approve":
        raise ValueError(f"Unsupported decision: {decision!r}")

    # Atomic lock: only one caller wins awaiting_approval -> creating (or takes over stale creating).
    cutoff_iso = utc_now_iso(now - timedelta(seconds=STALE_CREATING_SECONDS))
    try:
        prior = col.find_one_and_update(
            {
                "_id": task_id,
                "$or": [
                    {"status": "awaiting_approval"},
                    {"status": "creating", "_creating_at": {"$lte": cutoff_iso}},
                ],
            },
            {
                "$set": {
                    "status": "creating",
                    "_creating_at": now_iso,
                    "approval": approval_info,
                }
            },
            return_document=ReturnDocument.BEFORE,
        )
        if prior is None:
            _raise_missing_or_conflict(col, task_id)
    except (TaskNotFoundError, TaskConflictError, TaskStoreUnavailableError):
        raise
    except (PyMongoError, OSError) as exc:
        raise TaskStoreUnavailableError(f"MongoDB lock failed ({type(exc).__name__}).") from exc

    was_takeover = prior.get("status") == "creating"
    had_prior_attempt = any(
        isinstance(a, dict) and a.get("type") == "create_github_issue"
        for a in (prior.get("actions") or [])
    )
    check_first = was_takeover or had_prior_attempt
    token = os.getenv("GITHUB_TOKEN", "").strip()
    # Always target the configured dummy repository, never the commit's own repo.
    repo = os.getenv("GITHUB_ISSUE_REPO", "").strip()

    if not token or not repo:
        missing = [name for name, val in (("GITHUB_TOKEN", token), ("GITHUB_ISSUE_REPO", repo)) if not val]
        detail = f"Skipped GitHub issue creation: {' and '.join(missing)} not configured."
        action = {"type": "create_github_issue", "status": "skipped", "detail": detail, "url": None}
        step = {
            "name": "create_github_issue",
            "tool": "create_github_issue",
            "summary": detail,
            "ms": max(0, int(round((time.perf_counter() - t0) * 1000))),
        }
        return _finalize_creating(col, task_id, status="completed", action=action, step=step)

    if not _REPO_RE.match(repo):
        detail = f"Invalid GITHUB_ISSUE_REPO '{repo}'; expected 'owner/repo'."
        action = {"type": "create_github_issue", "status": "failed", "detail": detail, "url": None}
        step = {
            "name": "create_github_issue",
            "tool": "create_github_issue",
            "summary": detail,
            "ms": max(0, int(round((time.perf_counter() - t0) * 1000))),
        }
        return _finalize_creating(
            col, task_id, status="awaiting_approval", action=action, step=step, warning=detail
        )

    proposed = prior.get("proposed_action") or {}
    title = str(proposed.get("title") or f"[RiskGate] Review task {task_id[:8]}")
    body = str(proposed.get("body") or "")

    try:
        url, issue_number, recovered = _create_or_recover_issue(
            repo=repo,
            task_id=task_id,
            title=title,
            body=body,
            token=token,
            check_first=check_first,
        )
        verb = "Recovered and confirmed existing" if recovered else "Created and confirmed"
        detail = f"{verb} GitHub issue #{issue_number} in {repo}."
        action = {"type": "create_github_issue", "status": "done", "detail": detail, "url": url}
        step = {
            "name": "create_github_issue",
            "tool": "create_github_issue",
            "summary": detail,
            "ms": max(0, int(round((time.perf_counter() - t0) * 1000))),
        }
        return _finalize_creating(col, task_id, status="completed", action=action, step=step)
    except Exception as exc:
        logger.warning("GitHub issue creation failed for task %s (%s)", task_id, type(exc).__name__)
        detail = f"GitHub issue creation failed: {exc}"
        action = {"type": "create_github_issue", "status": "failed", "detail": detail, "url": None}
        step = {
            "name": "create_github_issue",
            "tool": "create_github_issue",
            "summary": detail,
            "ms": max(0, int(round((time.perf_counter() - t0) * 1000))),
        }
        return _finalize_creating(
            col, task_id, status="awaiting_approval", action=action, step=step, warning=detail
        )


def _finalize_creating(
    col,
    task_id: str,
    *,
    status: str,
    action: dict[str, Any],
    step: dict[str, Any],
    warning: str | None = None,
) -> dict[str, Any]:
    push_ops: dict[str, Any] = {"actions": action, "steps": step}
    if warning:
        push_ops["warnings"] = warning
    try:
        updated = col.find_one_and_update(
            {"_id": task_id},
            {
                "$set": {"status": status},
                "$unset": {"_creating_at": ""},
                "$push": push_ops,
            },
            return_document=ReturnDocument.AFTER,
        )
    except (PyMongoError, OSError) as exc:
        raise TaskStoreUnavailableError(f"MongoDB finalize failed ({type(exc).__name__}).") from exc
    if updated is None:
        raise TaskNotFoundError(f"Task '{task_id}' disappeared during approval.")
    return _doc_to_task(updated)
