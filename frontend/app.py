"""Streamlit frontend for RiskGate."""

from __future__ import annotations

from datetime import datetime, timezone
import html
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import urlparse

import streamlit as st

# Ensure sibling module `api.py` is importable from both repo root and /app.
_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import api

EXAMPLE_COMMIT_LINKS = [
    "https://github.com/apache/kafka/commit/6eacc0de303e4d29e083b89c1f53615c1dfa291e",
    "https://github.com/apache/cassandra/commit/37f5175935a37ce2c005335c2f486efb827b6eba",
]

EXAMPLE_QUESTION = (
    "What should a reviewer check when reviewing a large change across multiple modules?"
)

FEATURE_LABELS: dict[str, str] = {
    "la": "Lines added",
    "ld": "Lines deleted",
    "nf": "Files changed",
    "nd": "Distinct parent-folder names",
    "ns": "Top-level modules",
    "lt": "Lines of code before change",
    "fix": "Bug-fix commit",
    "ndev": "Developers who changed these files",
    "age": "Average time since last change",
    "nuc": "Prior changes to these files",
    "exp": "Author experience",
    "rexp": "Recent author experience",
    "sexp": "Author subsystem experience",
    "entropy": "Spread of changes across files",
}

ZONE_LABELS: dict[str, str] = {
    "low": "Low risk",
    "gray": "Gray zone",
    "high": "High risk",
}

STATUS_LABELS: dict[str, str] = {
    "completed": "Completed",
    "awaiting_approval": "Awaiting approval",
    "creating": "Creating issue",
    "rejected": "Rejected",
    "failed": "Failed",
}

DECIDED_BY_LABELS: dict[str, str] = {
    "rule": "threshold rule",
    "llm_judge": "LLM judge",
    "fallback_rule": "fallback rule",
}


def _init_state() -> None:
    """Initialize session_state keys once per browser session."""
    st.session_state.setdefault("request_input", "")
    st.session_state.setdefault("current_task", None)
    st.session_state.setdefault("request_error", None)
    st.session_state.setdefault("opened_history_task", None)
    st.session_state.setdefault("history_open_error", None)
    st.session_state.setdefault("approval_locked", set())
    st.session_state.setdefault("task_notices", {})
    st.session_state.setdefault("clear_token_keys", set())


def _fill_example(text: str) -> None:
    """Populate the request input box from an example button callback."""
    st.session_state["request_input"] = text


def _safe_http_url(url: Any) -> str | None:
    """Allow only http/https URLs before rendering clickable links."""
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return cleaned
    return None


def _markdown_link(label: str, url: str) -> str:
    """Build a Markdown link with escaped label brackets and encoded URL spaces."""
    safe_label = label.replace("[", r"\[").replace("]", r"\]")
    safe_url = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
    return f"[{safe_label}]({safe_url})"


_REF_DEF_RE = re.compile(r"^[ ]{0,3}\[([^\]]+)\]:", re.MULTILINE)
_ATX_HEADING_RE = re.compile(r"^((?:[ ]{0,3}>[ ]?)*)[ ]{0,3}#{1,6}[ \t]+(.+?)[ \t]*$")
_ATX_EMPTY_HEADING_RE = re.compile(r"^((?:[ ]{0,3}>[ ]?)*)[ ]{0,3}#{1,6}[ \t]*$")
_SETEXT_UNDERLINE_RE = re.compile(r"^[ ]{0,3}(?:=+|-+)[ \t]*$")
_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")


def _plain_image_text(alt: str) -> str:
    """Format stripped Markdown image alt text as safe plain text."""
    clean_alt = " ".join(alt.split()).replace("[", "(").replace("]", ")")
    return f"(image: {clean_alt})" if clean_alt else "(image)"


def _count_preceding_backslashes(text: str, index: int) -> int:
    count = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        count += 1
        pos -= 1
    return count


def _find_closing_bracket(text: str, open_index: int) -> int:
    """Find the matching ']' for '[' at open_index, or return -1."""
    depth = 1
    pos = open_index + 1
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "\\" and pos + 1 < n:
            pos += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return pos
        pos += 1
    return -1


def _find_inline_dest_end(text: str, open_paren: int) -> int:
    """Find the matching ')' for an inline Markdown image destination, or return -1."""
    depth = 1
    pos = open_paren + 1
    n = len(text)
    in_angle = False
    quote: str | None = None
    while pos < n:
        ch = text[pos]
        if ch == "\\" and pos + 1 < n:
            pos += 2
            continue
        if quote is not None:
            if ch == quote:
                quote = None
            pos += 1
            continue
        if in_angle:
            if ch in {">", "\n"}:
                in_angle = False
            pos += 1
            continue
        if ch == "<" and depth == 1:
            in_angle = True
        elif ch in {'"', "'"} and depth == 1 and pos > open_paren + 1 and text[pos - 1].isspace():
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return pos
        pos += 1
    return -1


def _strip_markdown_images(text: str, defined_refs: set[str] | None = None) -> str:
    """Turn inline and reference-style Markdown images into plain text; keep ordinary links."""
    if "![" not in text:
        return text
    if defined_refs is None:
        defined_refs = {" ".join(m.group(1).split()).lower() for m in _REF_DEF_RE.finditer(text)}

    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        if (
            text[pos] == "!"
            and pos + 1 < n
            and text[pos + 1] == "["
            and _count_preceding_backslashes(text, pos) % 2 == 0
        ):
            close_alt = _find_closing_bracket(text, pos + 1)
            if close_alt != -1:
                raw_alt = text[pos + 2 : close_alt]
                alt = _strip_markdown_images(raw_alt, defined_refs)
                after = close_alt + 1

                if after < n and text[after] == "(":
                    close_dest = _find_inline_dest_end(text, after)
                    if close_dest != -1:
                        out.append(_plain_image_text(alt))
                        pos = close_dest + 1
                        continue

                if after < n and text[after] == "[":
                    close_ref = _find_closing_bracket(text, after)
                    if close_ref != -1:
                        out.append(_plain_image_text(alt))
                        pos = close_ref + 1
                        continue

                norm_alt = " ".join(raw_alt.split()).lower()
                if norm_alt and norm_alt in defined_refs:
                    out.append(_plain_image_text(alt))
                    pos = close_alt + 1
                    continue

        out.append(text[pos])
        pos += 1

    return "".join(out)


def _format_heading_as_bold(heading_text: str) -> str:
    cleaned = re.sub(r"[ \t]+#+[ \t]*$", "", heading_text).strip()
    if cleaned.startswith("**") and cleaned.endswith("**") and len(cleaned) > 4:
        cleaned = cleaned[2:-2].strip()
    return f"**{cleaned}**" if cleaned else ""


def _demote_markdown_headings(text: str) -> str:
    """Render Markdown headings in the answer as bold lines instead of large headers."""
    out: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    for line in text.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
            elif (
                marker[0] == fence_char
                and len(marker) >= fence_len
                and line[fence_match.end():].strip() == ""
            ):
                fence_char = None
                fence_len = 0
            out.append(line)
            continue

        if fence_char is not None:
            out.append(line)
            continue

        atx = _ATX_HEADING_RE.match(line)
        if atx:
            prefix, body = atx.group(1), atx.group(2)
            out.append(f"{prefix}{_format_heading_as_bold(body)}")
            continue
        if _ATX_EMPTY_HEADING_RE.match(line):
            continue

        if (
            _SETEXT_UNDERLINE_RE.match(line)
            and out
            and out[-1].strip()
            and not out[-1].lstrip().startswith(("-", "*", "+", ">"))
            and not re.match(r"^[ ]{0,3}\d+[.)][ \t]", out[-1])
        ):
            out[-1] = _format_heading_as_bold(out[-1].strip())
            continue

        out.append(line)

    return "\n".join(out)


def _prepare_answer_markdown(text: str) -> str:
    """Neutralize Markdown images and demote headings before rendering untrusted answer text."""
    return _demote_markdown_headings(_strip_markdown_images(text))


def _format_timestamp(iso_value: Any) -> str:
    """Format an ISO-8601 UTC timestamp for display."""
    if not isinstance(iso_value, str) or not iso_value.strip():
        return "-"
    try:
        dt = datetime.fromisoformat(iso_value.strip())
    except ValueError:
        return iso_value.strip()
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def _truncate(text: Any, limit: int = 80) -> str:
    """Collapse whitespace and trim long strings for list rows."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: limit - 3]}..."


def _feature_label(feature: str) -> str:
    """Convert a short model feature code into a plain English name."""
    key = feature.strip().lower()
    if key in FEATURE_LABELS:
        return FEATURE_LABELS[key]
    return feature.replace("_", " ").strip().capitalize()


def _format_factor_value(value: Any) -> str:
    """Format a factor value cleanly without trailing .0 on whole numbers."""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else f"{value:.2f}"
    return str(value)


def _format_percentile(value: Any) -> str:
    """Format a percentile whether the backend returns 0-1 or 0-100."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    pct = value * 100.0 if (isinstance(value, float) and 0.0 < value <= 1.0) else float(value)
    return f"{pct:.0f}th pct"


def _component_status(value: Any, ok_text: str, down_text: str) -> tuple[bool, str]:
    """Turn a /health field (bool, string, or dict) into (is_ok, plain_label)."""
    if isinstance(value, bool):
        return (value, ok_text if value else down_text)
    if isinstance(value, dict):
        for flag_key in ("ok", "connected", "loaded", "ready"):
            if flag_key in value:
                is_ok = bool(value[flag_key])
                detail = value.get("detail") or value.get("error")
                if is_ok:
                    return (True, ok_text)
                return (False, f"{down_text} ({detail})" if detail else down_text)
        if "status" in value:
            return _component_status(value["status"], ok_text, down_text)
        return (False, down_text)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"ok", "healthy", "up", "connected", "loaded", "ready", "available", "true"}:
            return (True, ok_text)
        if not normalized:
            return (False, down_text)
        return (False, f"{down_text} ({value.strip()})")
    return (False, down_text)


def _format_api_error(exc: api.ApiError) -> str:
    """Turn an ApiError into a plain English message for the UI."""
    if exc.timed_out:
        return f"{exc} Please try again or check the backend logs."
    if exc.unreachable:
        return (
            f"Backend is unreachable at {api.get_backend_url()}. "
            "Check that the FastAPI server is running."
        )
    if exc.status_code == 503:
        return f"Service unavailable (503): {exc}"
    if exc.status_code is not None:
        return f"Backend returned an error ({exc.status_code}): {exc}"
    return str(exc)


def _task_zone(task: dict[str, Any]) -> str | None:
    """Return the effective risk zone for a task, if any."""
    gate = task.get("gate")
    if isinstance(gate, dict) and gate.get("zone"):
        return str(gate["zone"]).lower()
    prediction = task.get("prediction")
    if isinstance(prediction, dict) and prediction.get("zone"):
        return str(prediction["zone"]).lower()
    return None


def _find_action(task: dict[str, Any], action_type: str) -> dict[str, Any] | None:
    """Return the latest action matching action_type, if present."""
    actions = task.get("actions") or []
    for action in reversed(actions):
        if isinstance(action, dict) and action.get("type") == action_type:
            return action
    return None


def _decision_banner(task: dict[str, Any]) -> tuple[str, str]:
    """Return (streamlit_level, one_sentence_summary) for the top banner."""
    status = str(task.get("status") or "")
    route = str(task.get("route") or "")
    zone = _task_zone(task)
    issue_action = _find_action(task, "create_github_issue")

    if status == "awaiting_approval":
        if zone:
            return (
                "warning",
                f"Approval needed: review the proposed GitHub issue below for this {zone}-risk commit and approve or reject it.",
            )
        return (
            "warning",
            "Approval needed: review the proposed GitHub issue below and approve or reject it.",
        )

    if status == "creating":
        return (
            "info",
            "Approval recorded: RiskGate is currently creating the GitHub issue.",
        )

    if status == "rejected":
        return (
            "info",
            "Rejected: no GitHub issue was created for this request.",
        )

    if status == "failed":
        return (
            "error",
            "Request failed: review the warnings and action details below for what went wrong.",
        )

    if issue_action:
        issue_status = issue_action.get("status")
        if issue_status == "done":
            return ("success", "Approved and completed: the GitHub issue was created.")
        if issue_status == "skipped":
            return (
                "info",
                "Review completed: GitHub issue creation was skipped.",
            )
        if issue_status == "failed":
            return (
                "error",
                "Review completed, but creating the GitHub issue failed.",
            )

    if route == "unsupported":
        return (
            "warning",
            "Unsupported request: paste a GitHub commit link or ask a code-review question.",
        )

    if route == "question":
        return (
            "success",
            "Completed: your code-review question was answered from the retrieved guidance.",
        )

    return (
        "success",
        "Completed automatically: no GitHub issue approval is needed for this commit.",
    )


def _build_risk_bar_html(
    risk: float,
    lower: float,
    upper: float,
    zone_label: str,
) -> str:
    """Build an escaped HTML horizontal risk bar with low/gray/high cut-offs."""
    risk_pct = max(0.0, min(100.0, risk * 100.0))
    lower_pct = max(0.0, min(100.0, lower * 100.0))
    upper_pct = max(lower_pct, min(100.0, upper * 100.0))
    gray_width = upper_pct - lower_pct
    high_width = 100.0 - upper_pct

    safe_zone = html.escape(zone_label)
    safe_risk_text = html.escape(f"{risk_pct:.1f}%")
    safe_lower_text = html.escape(f"{lower_pct:.0f}%")
    safe_upper_text = html.escape(f"{upper_pct:.0f}%")

    # Keep lines unindented so Markdown does not interpret them as a code block.
    return (
        '<div style="margin: 0.5rem 0 1rem 0;">'
        '<div style="position: relative; height: 22px; display: flex; '
        'border-radius: 6px; border: 1px solid #CBD5E1; background: #F8FAFC;">'
        f'<div style="width: {lower_pct:.2f}%; background: #D9EFE3; '
        'border-radius: 5px 0 0 5px;"></div>'
        f'<div style="width: {gray_width:.2f}%; background: #F9ECC9;"></div>'
        f'<div style="width: {high_width:.2f}%; background: #F5D5D5; '
        'border-radius: 0 5px 5px 0;"></div>'
        f'<div style="position: absolute; left: {lower_pct:.2f}%; top: -3px; '
        'bottom: -3px; width: 2px; background: #475569;"></div>'
        f'<div style="position: absolute; left: {upper_pct:.2f}%; top: -3px; '
        'bottom: -3px; width: 2px; background: #475569;"></div>'
        f'<div style="position: absolute; left: {risk_pct:.2f}%; top: -5px; '
        'bottom: -5px; width: 4px; background: #0F172A; border-radius: 2px; '
        'transform: translateX(-50%);"></div>'
        "</div>"
        '<div style="position: relative; height: 1.4rem; font-size: 0.8rem; '
        'color: #475569; margin-top: 4px;">'
        '<span style="position: absolute; left: 0%;">0%</span>'
        f'<span style="position: absolute; left: {lower_pct:.2f}%; '
        f'transform: translateX(-50%);">{safe_lower_text}</span>'
        f'<span style="position: absolute; left: {upper_pct:.2f}%; '
        f'transform: translateX(-50%);">{safe_upper_text}</span>'
        '<span style="position: absolute; right: 0%;">100%</span>'
        "</div>"
        '<div style="font-size: 0.85rem; color: #334155;">'
        f"Score: <strong>{safe_risk_text}</strong> ({safe_zone}) | "
        f"Low &lt; {safe_lower_text} | Gray {safe_lower_text}-{safe_upper_text} | "
        f"High &gt;= {safe_upper_text}"
        "</div>"
        "</div>"
    )


def _collect_warnings(task: dict[str, Any]) -> list[str]:
    """Combine and deduplicate task-level and prediction-level warnings."""
    seen: set[str] = set()
    items: list[str] = []
    sources: list[Any] = [task.get("warnings")]
    prediction = task.get("prediction")
    if isinstance(prediction, dict):
        sources.append(prediction.get("warnings"))

    for source in sources:
        if not isinstance(source, list):
            continue
        for entry in source:
            text = str(entry).strip()
            if text and text not in seen:
                seen.add(text)
                items.append(text)
    return items


def _store_updated_task(updated: dict[str, Any]) -> None:
    """Keep both the Review tab and History tab synchronized after an approval."""
    updated_id = updated.get("task_id")
    current = st.session_state.get("current_task")
    if isinstance(current, dict) and current.get("task_id") == updated_id:
        st.session_state["current_task"] = updated
    opened = st.session_state.get("opened_history_task")
    if isinstance(opened, dict) and opened.get("task_id") == updated_id:
        st.session_state["opened_history_task"] = updated


def _handle_decision(
    task_id: str,
    decision: str,
    note: str,
    reviewer_token: str = "",
    token_key: str | None = None,
) -> None:
    """Send an approve/reject decision and handle conflicts or backend errors."""
    st.session_state["approval_locked"].add(task_id)
    try:
        with st.spinner("Submitting decision..."):
            updated = api.submit_approval(
                task_id,
                decision,
                note,
                reviewer_token=reviewer_token or None,
            )
    except api.ApiError as exc:
        if exc.status_code == 403:
            st.session_state["approval_locked"].discard(task_id)
            st.session_state["task_notices"][task_id] = (
                "error",
                f"Approval refused (403): {exc} Check the Reviewer token and backend REVIEWER_TOKEN setting.",
            )
        elif exc.status_code == 409:
            # Another reviewer already decided; reload the task so the screen matches server state.
            try:
                reloaded = api.get_task(task_id)
            except api.ApiError as reload_exc:
                st.session_state["task_notices"][task_id] = (
                    "warning",
                    "Someone else already decided on this request, and reloading it failed: "
                    f"{_format_api_error(reload_exc)}",
                )
            else:
                _store_updated_task(reloaded)
                if reloaded.get("status") == "awaiting_approval":
                    st.session_state["approval_locked"].discard(task_id)
                st.session_state["task_notices"][task_id] = (
                    "warning",
                    "Someone else already decided on this request. The latest state has been loaded.",
                )
        elif exc.status_code == 503:
            st.session_state["approval_locked"].discard(task_id)
            st.session_state["task_notices"][task_id] = (
                "error",
                "Database (MongoDB) is unavailable, so the approval decision could not be saved.",
            )
        elif exc.status_code == 404:
            st.session_state["task_notices"][task_id] = (
                "error",
                "This task was not found on the backend.",
            )
        else:
            st.session_state["approval_locked"].discard(task_id)
            st.session_state["task_notices"][task_id] = (
                "error",
                f"Could not submit decision: {_format_api_error(exc)}",
            )
    else:
        _store_updated_task(updated)
        if updated.get("status") == "awaiting_approval":
            st.session_state["approval_locked"].discard(task_id)
        st.session_state["task_notices"].pop(task_id, None)
    finally:
        if token_key:
            st.session_state["clear_token_keys"].add(token_key)


def _render_banner(level: str, message: str) -> None:
    """Render a Streamlit alert callout for a given severity level."""
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    elif level == "error":
        st.error(message)
    else:
        st.info(message)


def render_sidebar() -> api.ApiError | None:
    """Show backend, database, and model health in the sidebar."""
    with st.sidebar:
        st.header("System status")

        try:
            health = api.get_health()
        except api.ApiError as exc:
            st.error("Backend is unreachable.")
            st.markdown("**Backend:** Down (unreachable)", unsafe_allow_html=False)
            st.markdown("**Database:** Unknown (backend offline)", unsafe_allow_html=False)
            st.markdown("**Model:** Unknown (backend offline)", unsafe_allow_html=False)
            st.button("Refresh status", key="refresh_health")
            return exc

        backend_ok, backend_text = _component_status(
            health.get("status"),
            "Online",
            "Degraded",
        )
        mongo_ok, mongo_text = _component_status(
            health.get("mongo"),
            "Connected",
            "Unavailable",
        )
        model_ok, model_text = _component_status(
            health.get("model"),
            "Loaded",
            "Not loaded",
        )

        st.markdown(f"**Backend:** {backend_text}", unsafe_allow_html=False)
        st.markdown(f"**Database:** {mongo_text}", unsafe_allow_html=False)
        st.markdown(f"**Model:** {model_text}", unsafe_allow_html=False)

        if not backend_ok:
            st.warning("The backend reported a degraded status.")
        if not mongo_ok:
            st.warning(
                "MongoDB is down. Saving history and approving issues are currently unavailable."
            )
        if not model_ok:
            st.warning(
                "The defect-risk model is not loaded. Commit scoring is currently unavailable."
            )

        st.button("Refresh status", key="refresh_health")
        return None


def _render_prediction_and_factors(task: dict[str, Any]) -> None:
    """Render calibrated risk, cut-off bar, and risk factors."""
    prediction = task.get("prediction")
    if not isinstance(prediction, dict):
        return

    st.subheader("Defect risk estimate")

    commit = prediction.get("commit")
    if isinstance(commit, dict):
        repo = str(commit.get("repo") or "Unknown repository")
        sha = str(commit.get("sha") or "")
        short_sha = sha[:7] if sha else ""
        commit_label = f"{repo}@{short_sha}" if short_sha else repo
        commit_url = _safe_http_url(commit.get("html_url"))
        author_date = _format_timestamp(commit.get("author_date"))

        if commit_url:
            st.markdown(
                f"Commit: {_markdown_link(commit_label, commit_url)} | Date: {author_date}",
                unsafe_allow_html=False,
            )
        else:
            st.markdown(
                f"Commit: {commit_label} | Date: {author_date}",
                unsafe_allow_html=False,
            )
        if commit.get("message"):
            first_line = str(commit["message"]).splitlines()[0].strip()
            st.text(f"Message: {first_line}")

    risk_val = prediction.get("risk_calibrated")
    if not isinstance(risk_val, (int, float)) or isinstance(risk_val, bool):
        risk_val = prediction.get("risk_raw", 0.0)
    risk = float(risk_val) if isinstance(risk_val, (int, float)) else 0.0

    thresholds = prediction.get("thresholds") or {}
    cal_thresholds = thresholds.get("calibrated") if isinstance(thresholds, dict) else {}
    if not isinstance(cal_thresholds, dict):
        cal_thresholds = {}
    lower = float(cal_thresholds.get("lower", 0.26))
    upper = float(cal_thresholds.get("upper", 0.70))

    zone_key = _task_zone(task) or "unknown"
    zone_label = ZONE_LABELS.get(zone_key, zone_key.capitalize())

    col_risk, col_zone, col_cutoffs = st.columns(3)
    col_risk.metric("Calibrated risk", f"{risk * 100:.1f}%")
    col_zone.metric("Risk zone", zone_label)
    col_cutoffs.metric("Cut-offs", f"{lower * 100:.0f}% / {upper * 100:.0f}%")

    st.markdown(
        _build_risk_bar_html(risk, lower, upper, zone_label),
        unsafe_allow_html=True,
    )

    gate = task.get("gate")
    if isinstance(gate, dict):
        decision_text = (
            "Needs approval" if gate.get("decision") == "needs_approval" else "Automatic"
        )
        decided_by_raw = str(gate.get("decided_by") or "")
        decided_by = DECIDED_BY_LABELS.get(decided_by_raw, decided_by_raw or "rule")
        st.caption(f"Gate decision: {decision_text} (decided by {decided_by})")

        judge = gate.get("judge")
        if isinstance(judge, dict):
            prob = judge.get("probability")
            if isinstance(prob, (int, float)) and not isinstance(prob, bool):
                st.caption(f"Judge estimated defect probability: {prob * 100:.1f}%")
            if judge.get("reason"):
                st.text(f"Judge note: {judge['reason']}")

    # Section 3: factors that raise and lower risk with plain names.
    top_factors = prediction.get("top_factors")
    if isinstance(top_factors, list) and top_factors:
        st.subheader("Key risk factors")
        raising: list[dict[str, Any]] = []
        lowering: list[dict[str, Any]] = []
        for factor in top_factors:
            if not isinstance(factor, dict):
                continue
            direction = str(factor.get("direction") or "").lower()
            contrib = factor.get("contribution")
            if direction == "raises" or (
                not direction and isinstance(contrib, (int, float)) and contrib >= 0
            ):
                raising.append(factor)
            else:
                lowering.append(factor)

        col_raise, col_lower = st.columns(2)
        with col_raise:
            st.markdown("**Factors raising risk**", unsafe_allow_html=False)
            if not raising:
                st.caption("None among the top factors.")
            else:
                for factor in raising:
                    st.markdown(_format_factor_line(factor), unsafe_allow_html=False)

        with col_lower:
            st.markdown("**Factors lowering risk**", unsafe_allow_html=False)
            if not lowering:
                st.caption("None among the top factors.")
            else:
                for factor in lowering:
                    st.markdown(_format_factor_line(factor), unsafe_allow_html=False)


def _format_factor_line(factor: dict[str, Any]) -> str:
    """Format one factor bullet using plain English names."""
    label = _feature_label(str(factor.get("feature") or "Unknown factor"))
    value_str = _format_factor_value(factor.get("value", "-"))
    details: list[str] = []
    pct_str = _format_percentile(factor.get("percentile"))
    if pct_str:
        details.append(pct_str)
    contrib = factor.get("contribution")
    if isinstance(contrib, (int, float)) and not isinstance(contrib, bool):
        details.append(f"{contrib:+.3f}")
    suffix = f" ({', '.join(details)})" if details else ""
    return f"- **{label}:** {value_str}{suffix}"


def _render_sources(task: dict[str, Any]) -> None:
    """Render cited guidance sources with links and licenses."""
    st.subheader("Sources")
    citations = task.get("citations") or []
    if not isinstance(citations, list) or not citations:
        st.caption("No external guidance sources were cited for this request.")
        return

    for pos, item in enumerate(citations, start=1):
        if not isinstance(item, dict):
            continue
        index = item.get("index") or pos
        title = str(item.get("title") or item.get("source") or f"Source {index}")
        heading = str(item.get("heading") or "").strip()
        label = heading or title
        url = _safe_http_url(item.get("url"))
        license_text = str(item.get("license") or "Not specified")

        ref_text = _markdown_link(label, url) if url else label
        st.markdown(
            f"{index}. {ref_text} (License: {license_text})",
            unsafe_allow_html=False,
        )


def _render_steps(task: dict[str, Any]) -> None:
    """Render the agent execution trace inside a collapsed expander."""
    with st.expander("What the agent did", expanded=False):
        steps = task.get("steps") or []
        if not isinstance(steps, list) or not steps:
            st.caption("No agent steps were recorded for this request.")
            return

        total_ms = 0
        has_ms = False
        for idx, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                continue
            name = str(step.get("name") or f"Step {idx}")
            tool = step.get("tool")
            summary = str(step.get("summary") or "").strip()
            ms = step.get("ms")
            tool_part = f" (tool: {tool})" if tool else ""
            if isinstance(ms, (int, float)) and not isinstance(ms, bool):
                total_ms += int(ms)
                has_ms = True
                time_part = f" - {int(ms)} ms"
            else:
                time_part = ""
            st.markdown(f"**{idx}. {name}**{tool_part}{time_part}", unsafe_allow_html=False)
            if summary:
                st.text(summary)

        if has_ms:
            st.caption(f"Total recorded step time: {total_ms} ms")


def _render_warnings_and_scope(task: dict[str, Any]) -> None:
    """Display fallback mode, out-of-scope reasons, and warnings prominently."""
    if task.get("mode") == "fallback":
        st.warning(
            "Fallback mode: the language model was unavailable or failed, "
            "so RiskGate used fixed rules instead."
        )

    prediction = task.get("prediction")
    if isinstance(prediction, dict):
        reasons = [str(r).strip() for r in (prediction.get("scope_reasons") or []) if str(r).strip()]
        if prediction.get("in_scope") is False or reasons:
            lines = ["Out of scope: treat this defect-risk estimate with caution."]
            lines.extend(f"- {reason}" for reason in reasons)
            st.warning("\n".join(lines))

    warnings = _collect_warnings(task)
    if warnings:
        lines = ["Warnings:"]
        lines.extend(f"- {item}" for item in warnings)
        st.warning("\n".join(lines))


def _render_approval_and_actions(task: dict[str, Any], key_prefix: str) -> None:
    """Render proposed issue approval controls and final action outcomes."""
    task_id = str(task.get("task_id") or "")
    status = str(task.get("status") or "")
    proposed = task.get("proposed_action")
    approval = task.get("approval")
    actions = task.get("actions") or []
    notice = st.session_state["task_notices"].get(task_id)

    has_approval_block = (
        status == "awaiting_approval"
        or isinstance(proposed, dict)
        or isinstance(approval, dict)
    )

    if has_approval_block:
        st.subheader("Proposed GitHub issue")
        if isinstance(proposed, dict):
            repo = str(proposed.get("repo") or "(not specified)")
            title = str(proposed.get("title") or "")
            body = str(proposed.get("body") or "")
            # Render verbatim text, never parsed Markdown or HTML.
            preview = f"Repository: {repo}\nTitle: {title}\n\n{body}"
            st.code(preview, language=None)
        elif status == "awaiting_approval":
            st.info("No issue draft was attached to this request.")

        buttons_disabled = (
            status != "awaiting_approval"
            or task_id in st.session_state["approval_locked"]
        )

        note_value = st.text_input(
            "Optional note",
            key=f"{key_prefix}_note_{task_id}",
            disabled=buttons_disabled,
            placeholder="Optional context for your decision",
        )
        token_key = f"{key_prefix}_token_{task_id}"
        if token_key in st.session_state["clear_token_keys"]:
            st.session_state["clear_token_keys"].discard(token_key)
            st.session_state[token_key] = ""
        token_value = st.text_input(
            "Reviewer token",
            type="password",
            key=token_key,
            disabled=buttons_disabled,
            placeholder="Required when REVIEWER_TOKEN is set on the backend",
        )

        col_approve, col_reject = st.columns(2)
        approve_clicked = col_approve.button(
            "Approve and create issue",
            type="primary",
            disabled=buttons_disabled,
            key=f"{key_prefix}_approve_{task_id}",
        )
        reject_clicked = col_reject.button(
            "Reject",
            disabled=buttons_disabled,
            key=f"{key_prefix}_reject_{task_id}",
        )

        if approve_clicked:
            _handle_decision(task_id, "approve", note_value, token_value, token_key)
            st.rerun()
        if reject_clicked:
            _handle_decision(task_id, "reject", note_value, token_value, token_key)
            st.rerun()

    if notice:
        _render_banner(notice[0], notice[1])

    if isinstance(approval, dict):
        decision_word = str(approval.get("decision") or "").capitalize()
        decided_at = _format_timestamp(approval.get("decided_at"))
        st.caption(f"Recorded decision: {decision_word} at {decided_at}")
        if approval.get("note"):
            st.text(f"Reviewer note: {approval['note']}")

    for action in actions:
        if not isinstance(action, dict):
            continue
        action_type = action.get("type")
        action_status = action.get("status")
        detail = str(action.get("detail") or "").strip()
        url = _safe_http_url(action.get("url"))

        if action_type == "create_github_issue":
            if action_status == "done":
                if url:
                    st.success(f"GitHub issue created: {_markdown_link(url, url)}")
                    if detail:
                        st.caption(detail)
                else:
                    st.success(detail or "GitHub issue created.")
            elif action_status == "skipped":
                st.info(
                    f"GitHub issue creation skipped: {detail or 'No reason provided.'}"
                )
            elif action_status == "failed":
                st.error(
                    f"GitHub issue creation failed: {detail or 'Unknown error.'}"
                )
        elif action_type == "save_report":
            if action_status == "failed":
                st.warning(f"Saving report failed: {detail or 'Unknown error.'}")
            elif detail:
                st.caption(f"Report ({action_status}): {detail}")


def render_task(task: dict[str, Any], key_prefix: str) -> None:
    """Render one Task in the required display order."""
    # 1. Decision banner
    level, banner_text = _decision_banner(task)
    _render_banner(level, banner_text)

    created = _format_timestamp(task.get("created_at"))
    route = str(task.get("route") or "-")
    status_label = STATUS_LABELS.get(str(task.get("status") or ""), str(task.get("status") or "-"))
    mode_label = "Fallback (fixed rules)" if task.get("mode") == "fallback" else "LLM"
    st.caption(f"Time: {created} | Route: {route} | Status: {status_label} | Mode: {mode_label}")

    # 2 & 3. Calibrated risk with cut-off bar, then plain-name risk factors
    _render_prediction_and_factors(task)

    # 4. Answer (untrusted text: never unsafe_allow_html, no remote images, headings as bold lines)
    st.subheader("Review advice")
    answer = str(task.get("answer") or "").strip()
    if answer:
        st.markdown(_prepare_answer_markdown(answer), unsafe_allow_html=False)
    else:
        st.info("No written advice was returned for this request.")

    # 5. Sources as links with license
    _render_sources(task)

    # 6. Expander "What the agent did" listing steps
    _render_steps(task)

    # 7. Warnings, fallback mode, and out-of-scope reasons
    _render_warnings_and_scope(task)

    # 8. Approval UI (when awaiting or decided) and action results
    _render_approval_and_actions(task, key_prefix=key_prefix)


def render_review_tab() -> None:
    """Render the main request input form and active task result."""
    request_text = st.text_area(
        "GitHub commit URL or code-review question",
        key="request_input",
        max_chars=4000,
        height=110,
        placeholder="Paste a GitHub commit URL or ask a code-review question...",
    )

    col_low, col_high, col_question = st.columns(3)
    col_low.button(
        "Low-risk commit",
        key="example_low",
        on_click=_fill_example,
        args=(EXAMPLE_COMMIT_LINKS[0],),
    )
    col_high.button(
        "High-risk commit",
        key="example_high",
        on_click=_fill_example,
        args=(EXAMPLE_COMMIT_LINKS[1],),
    )
    col_question.button(
        "Document question",
        key="example_question",
        on_click=_fill_example,
        args=(EXAMPLE_QUESTION,),
    )

    if st.button("Run review", type="primary", key="submit_request"):
        cleaned = request_text.strip()
        if not cleaned:
            st.warning("Enter a GitHub commit link or a code-review question first.")
        elif len(cleaned) > 4000:
            st.warning("Requests must be 4,000 characters or fewer.")
        else:
            with st.spinner("Analyzing request (this may take up to 2 minutes)..."):
                try:
                    task = api.run_agent(cleaned, timeout=api.AGENT_TIMEOUT)
                except api.ApiError as exc:
                    st.session_state["request_error"] = _format_api_error(exc)
                    st.session_state["current_task"] = None
                else:
                    st.session_state["request_error"] = None
                    st.session_state["current_task"] = task
                    task_id = str(task.get("task_id") or "")
                    st.session_state["task_notices"].pop(task_id, None)
                    if task.get("status") == "awaiting_approval":
                        st.session_state["approval_locked"].discard(task_id)

    if st.session_state.get("request_error"):
        st.error(st.session_state["request_error"])

    current_task = st.session_state.get("current_task")
    if isinstance(current_task, dict):
        st.divider()
        render_task(current_task, key_prefix="review")


def render_history_tab(health_error: api.ApiError | None) -> None:
    """Render the Recent requests tab from GET /tasks."""
    opened_task = st.session_state.get("opened_history_task")
    if isinstance(opened_task, dict):
        if st.button("Back to recent requests", key="back_to_history"):
            st.session_state["opened_history_task"] = None
            st.session_state["history_open_error"] = None
            st.rerun()
        st.divider()
        render_task(opened_task, key_prefix="history")
        return

    if st.session_state.get("history_open_error"):
        st.error(st.session_state["history_open_error"])

    if health_error is not None and health_error.unreachable:
        st.error("Backend is unreachable. Recent requests cannot be loaded.")
        return

    try:
        tasks = api.list_tasks(limit=20)
    except api.ApiError as exc:
        if exc.status_code == 503:
            st.error("Database (MongoDB) is unavailable, so recent requests cannot be loaded.")
        else:
            st.error(f"Could not load recent requests: {_format_api_error(exc)}")
        return

    if not tasks:
        st.info(
            "No recent requests yet. Run a commit check or code-review question in the Review tab."
        )
        return

    hdr_time, hdr_req, hdr_zone, hdr_status, hdr_action = st.columns([2, 4, 1.3, 1.8, 1.1])
    hdr_time.markdown("**Time**", unsafe_allow_html=False)
    hdr_req.markdown("**Request**", unsafe_allow_html=False)
    hdr_zone.markdown("**Zone**", unsafe_allow_html=False)
    hdr_status.markdown("**Status**", unsafe_allow_html=False)
    hdr_action.markdown("**Action**", unsafe_allow_html=False)
    st.divider()

    for idx, item in enumerate(tasks):
        if not isinstance(item, dict):
            continue
        task_id = str(item.get("task_id") or idx)
        zone_key = _task_zone(item)
        zone_text = ZONE_LABELS.get(zone_key, "-") if zone_key else "-"
        status_key = str(item.get("status") or "")
        status_text = STATUS_LABELS.get(status_key, status_key or "-")

        c_time, c_req, c_zone, c_status, c_action = st.columns([2, 4, 1.3, 1.8, 1.1])
        c_time.caption(_format_timestamp(item.get("created_at")))
        c_req.text(_truncate(item.get("request"), 80))
        c_zone.caption(zone_text)
        c_status.caption(status_text)

        if c_action.button("Open", key=f"open_task_{task_id}"):
            try:
                full_task = api.get_task(task_id)
            except api.ApiError as exc:
                st.session_state["history_open_error"] = (
                    f"Could not open task {task_id}: {_format_api_error(exc)}"
                )
            else:
                st.session_state["history_open_error"] = None
                st.session_state["opened_history_task"] = full_task
                st.session_state["task_notices"].pop(task_id, None)
                if full_task.get("status") == "awaiting_approval":
                    st.session_state["approval_locked"].discard(task_id)
                st.rerun()


def main() -> None:
    st.set_page_config(page_title="RiskGate", layout="centered")
    _init_state()

    st.title("RiskGate")
    st.caption(
        "Defect-risk screening, code-review guidance, and human-approved GitHub issue creation."
    )

    health_error = render_sidebar()

    tab_review, tab_history = st.tabs(["Review", "Recent requests"])
    with tab_review:
        render_review_tab()
    with tab_history:
        render_history_tab(health_error)


main()
