"""Streamlit AppTest suite for the RiskGate frontend with a faked api module."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT_DIR / "frontend"
APP_PATH = FRONTEND_DIR / "app.py"

if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

import api as real_api


class FakeApi(types.ModuleType):
    """In-memory replacement for frontend/api.py (no network calls)."""

    def __init__(self) -> None:
        super().__init__("api")
        self.ApiError = real_api.ApiError
        self.AGENT_TIMEOUT = real_api.AGENT_TIMEOUT
        self.backend_url = "http://fake-backend:8000"
        self.health_response: dict[str, Any] = {
            "status": "ok",
            "mongo": True,
            "model": True,
        }
        self.health_error: Exception | None = None
        self.agent_response: dict[str, Any] | None = None
        self.agent_error: Exception | None = None
        self.tasks: list[dict[str, Any]] = []
        self.tasks_by_id: dict[str, dict[str, Any]] = {}
        self.list_tasks_error: Exception | None = None
        self.approve_response: dict[str, Any] | None = None
        self.approve_error: Exception | None = None
        self.calls: list[tuple[str, Any]] = []

    def get_backend_url(self) -> str:
        return self.backend_url

    def get_health(self, timeout: float = 3.0) -> dict[str, Any]:
        self.calls.append(("get_health", timeout))
        if self.health_error is not None:
            raise self.health_error
        return deepcopy(self.health_response)

    def run_agent(self, request_text: str, timeout: float = 120.0) -> dict[str, Any]:
        self.calls.append(("run_agent", request_text))
        if self.agent_error is not None:
            raise self.agent_error
        assert self.agent_response is not None
        return deepcopy(self.agent_response)

    def list_tasks(self, limit: int = 20, timeout: float = 10.0) -> list[dict[str, Any]]:
        self.calls.append(("list_tasks", limit))
        if self.list_tasks_error is not None:
            raise self.list_tasks_error
        return deepcopy(self.tasks[:limit])

    def get_task(self, task_id: str, timeout: float = 10.0) -> dict[str, Any]:
        self.calls.append(("get_task", task_id))
        if task_id not in self.tasks_by_id:
            raise self.ApiError("Task not found", status_code=404)
        return deepcopy(self.tasks_by_id[task_id])

    def submit_approval(
        self,
        task_id: str,
        decision: str,
        note: str | None = None,
        timeout: float = 30.0,
        reviewer_token: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("submit_approval", (task_id, decision, note, reviewer_token)))
        if self.approve_error is not None:
            raise self.approve_error
        assert self.approve_response is not None
        return deepcopy(self.approve_response)


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    fake = FakeApi()
    monkeypatch.setitem(sys.modules, "api", fake)
    return fake


def _make_commit_task(
    *,
    task_id: str = "task-1",
    status: str = "awaiting_approval",
    mode: str = "llm",
    in_scope: bool = True,
    scope_reasons: list[str] | None = None,
    warnings: list[str] | None = None,
    commit_message: str = "HBASE-1234 Refactor region assignment",
    answer: str = "Focus review on locking and rollback paths.",
    proposed_body: str = "## Findings\nCheck lock ordering carefully.",
    actions: list[dict[str, Any]] | None = None,
    approval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "created_at": "2026-12-24T10:15:00Z",
        "request": "https://github.com/apache/hbase/commit/05c1309b3c4ef5eb2634a84339f608fc4e694318",
        "route": "commit",
        "status": status,
        "mode": mode,
        "answer": answer,
        "prediction": {
            "commit": {
                "repo": "apache/hbase",
                "sha": "05c1309b3c4ef5eb2634a84339f608fc4e694318",
                "message": commit_message,
                "author_date": "2026-12-20T09:00:00Z",
                "html_url": "https://github.com/apache/hbase/commit/05c1309b3c4ef5eb2634a84339f608fc4e694318",
            },
            "features": {"la": 420, "ld": 180, "nf": 12, "nd": 4, "ns": 1},
            "risk_raw": 0.81,
            "risk_calibrated": 0.784,
            "zone": "high",
            "thresholds": {
                "raw": {"upper": 0.72, "lower": 0.30},
                "calibrated": {"upper": 0.70, "lower": 0.26},
                "zone_basis": "calibrated",
            },
            "top_factors": [
                {"feature": "la", "value": 420, "percentile": 95, "contribution": 0.18, "direction": "raises"},
                {"feature": "ld", "value": 180, "percentile": 88, "contribution": 0.09, "direction": "raises"},
                {"feature": "nf", "value": 12, "percentile": 91, "contribution": 0.11, "direction": "raises"},
                {"feature": "nd", "value": 4, "percentile": 82, "contribution": 0.05, "direction": "raises"},
                {"feature": "ns", "value": 1, "percentile": 20, "contribution": -0.06, "direction": "lowers"},
            ],
            "in_scope": in_scope,
            "scope_reasons": scope_reasons or [],
            "warnings": [],
            "model": {"name": "jit_lr_v1"},
        },
        "passages": [],
        "citations": [
            {
                "index": 1,
                "source": "google-eng-practices",
                "title": "Small CLs",
                "heading": "Small CLs > Splitting CLs",
                "url": "https://google.github.io/eng-practices/review/developer/small-cls.html",
                "license": "CC-BY-3.0",
            }
        ],
        "gate": {
            "zone": "high",
            "decision": "needs_approval",
            "decided_by": "rule",
            "judge": None,
        },
        "proposed_action": {
            "type": "create_github_issue",
            "repo": "apache/hbase",
            "title": "High-risk commit review: 05c1309",
            "body": proposed_body,
        },
        "actions": actions or [],
        "approval": approval,
        "steps": [
            {"name": "Fetch commit", "tool": "github_commit", "summary": "Loaded commit metadata", "ms": 210},
            {"name": "Score defect risk", "tool": "predict", "summary": "Calibrated risk 0.784", "ms": 45},
            {"name": "Retrieve guidance", "tool": "rag", "summary": "Retrieved 1 source", "ms": 60},
        ],
        "warnings": warnings or [],
    }


def _run_app() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=10)
    at.run()
    return at


def test_sidebar_status_and_empty_history(fake_api: FakeApi) -> None:
    fake_api.health_response = {"status": "degraded", "mongo": False, "model": False}
    fake_api.tasks = []

    at = _run_app()
    assert not at.exception

    sidebar_text = "\n".join(m.value for m in at.sidebar.markdown)
    assert "Degraded" in sidebar_text
    assert "Unavailable" in sidebar_text
    assert "Not loaded" in sidebar_text
    assert len(at.sidebar.warning) >= 2
    assert not any("backend url" in c.value.lower() for c in at.sidebar.caption)

    history_info = "\n".join(i.value for i in at.tabs[1].info)
    assert "No recent requests yet" in history_info


def test_backend_unreachable_messages(fake_api: FakeApi) -> None:
    fake_api.health_error = fake_api.ApiError("Backend is unreachable.", unreachable=True)
    fake_api.agent_error = fake_api.ApiError("Backend is unreachable.", unreachable=True)

    at = _run_app()
    assert not at.exception
    assert any("unreachable" in e.value.lower() for e in at.sidebar.error)
    assert any("unreachable" in e.value.lower() for e in at.tabs[1].error)

    at.text_area(key="request_input").set_value("How should I review concurrency changes?")
    at.button(key="submit_request").click().run()
    assert not at.exception
    assert any("unreachable" in e.value.lower() for e in at.tabs[0].error)


def test_example_buttons_and_no_resubmit_on_rerun(fake_api: FakeApi) -> None:
    fake_api.agent_response = _make_commit_task(status="completed")

    at = _run_app()
    at.button(key="example_low").click().run()
    assert (
        at.text_area(key="request_input").value
        == "https://github.com/apache/kafka/commit/6eacc0de303e4d29e083b89c1f53615c1dfa291e"
    )

    at.button(key="example_question").click().run()
    assert "reviewer check" in at.text_area(key="request_input").value.lower()

    at.button(key="example_high").click().run()
    assert (
        at.text_area(key="request_input").value
        == "https://github.com/apache/cassandra/commit/37f5175935a37ce2c005335c2f486efb827b6eba"
    )
    at.button(key="submit_request").click().run()
    assert not at.exception

    agent_calls = [c for c in fake_api.calls if c[0] == "run_agent"]
    assert len(agent_calls) == 1

    # Rerunning the script must display session_state without calling /agent again.
    at.run()
    assert not at.exception
    agent_calls_after = [c for c in fake_api.calls if c[0] == "run_agent"]
    assert len(agent_calls_after) == 1


def test_result_sections_order_plain_factors_fallback_and_warnings(fake_api: FakeApi) -> None:
    fake_api.agent_response = _make_commit_task(
        status="awaiting_approval",
        mode="fallback",
        in_scope=False,
        scope_reasons=["Commit touches generated protobuf files"],
        warnings=["GitHub rate limit is close to threshold"],
    )

    at = _run_app()
    at.button(key="example_high").click().run()
    at.button(key="submit_request").click().run()
    assert not at.exception

    # Required section order in the Review tab.
    subheaders = [h.value for h in at.tabs[0].subheader]
    assert subheaders == [
        "Defect risk estimate",
        "Key risk factors",
        "Review advice",
        "Sources",
        "Proposed GitHub issue",
    ]

    metrics = {m.label: m.value for m in at.tabs[0].metric}
    assert metrics["Calibrated risk"] == "78.4%"
    assert metrics["Risk zone"] == "High risk"
    assert metrics["Cut-offs"] == "26% / 70%"

    review_md = "\n".join(m.value for m in at.tabs[0].markdown)
    for plain_name in (
        "Lines added",
        "Lines deleted",
        "Files changed",
        "Distinct parent-folder names",
        "Top-level modules",
    ):
        assert plain_name in review_md

    assert "Small CLs > Splitting CLs" in review_md
    assert "Small CLs - Small CLs" not in review_md
    assert "CC-BY-3.0" in review_md
    assert "Focus review on locking and rollback paths." in review_md

    expanders = [e for e in at.tabs[0].expander if e.label == "What the agent did"]
    assert len(expanders) == 1
    steps_md = "\n".join(m.value for m in expanders[0].markdown)
    assert "Fetch commit" in steps_md
    assert "Score defect risk" in steps_md

    warnings_text = "\n".join(w.value for w in at.tabs[0].warning)
    assert "Fallback mode" in warnings_text
    assert "Out of scope" in warnings_text
    assert "generated protobuf files" in warnings_text
    assert "GitHub rate limit" in warnings_text


def test_approval_approve_disables_buttons_and_shows_issue_link(fake_api: FakeApi) -> None:
    pending = _make_commit_task(
        task_id="task-approve",
        status="awaiting_approval",
        proposed_body="## Raw markdown heading\n<script>alert(1)</script>",
    )
    approved = _make_commit_task(
        task_id="task-approve",
        status="completed",
        actions=[
            {
                "type": "create_github_issue",
                "status": "done",
                "detail": "Created issue #42",
                "url": "https://github.com/apache/hbase/issues/42",
            }
        ],
        approval={
            "decision": "approve",
            "note": "Needs follow-up <script>x</script>",
            "decided_at": "2026-12-24T10:20:00Z",
        },
    )
    fake_api.agent_response = pending
    fake_api.approve_response = approved

    at = _run_app()
    at.button(key="example_high").click().run()
    at.button(key="submit_request").click().run()

    # Proposed issue is displayed verbatim in st.code, not rendered markup.
    assert any("## Raw markdown heading" in c.value for c in at.tabs[0].code)
    assert not at.tabs[0].button(key="review_approve_task-approve").disabled
    assert not at.tabs[0].button(key="review_reject_task-approve").disabled

    at.tabs[0].text_input(key="review_note_task-approve").set_value(
        "Needs follow-up <script>x</script>"
    )
    at.tabs[0].text_input(key="review_token_task-approve").set_value("secret-reviewer-tok")
    at.tabs[0].button(key="review_approve_task-approve").click().run()
    assert not at.exception

    assert (
        "submit_approval",
        ("task-approve", "approve", "Needs follow-up <script>x</script>", "secret-reviewer-tok"),
    ) in fake_api.calls
    assert at.tabs[0].text_input(key="review_token_task-approve").value == ""
    assert "secret-reviewer-tok" not in str(at.session_state["current_task"])
    assert at.tabs[0].button(key="review_approve_task-approve").disabled
    assert at.tabs[0].button(key="review_reject_task-approve").disabled
    assert any(
        "https://github.com/apache/hbase/issues/42" in s.value
        for s in at.tabs[0].success
    )
    assert any(
        "Needs follow-up <script>x</script>" in t.value
        for t in at.tabs[0].text
    )


def test_approval_409_reloads_task_and_explains_conflict(fake_api: FakeApi) -> None:
    pending = _make_commit_task(task_id="task-conflict", status="awaiting_approval")
    already_done = _make_commit_task(
        task_id="task-conflict",
        status="completed",
        actions=[
            {
                "type": "create_github_issue",
                "status": "skipped",
                "detail": "GITHUB_TOKEN is not configured",
                "url": None,
            }
        ],
        approval={
            "decision": "approve",
            "note": None,
            "decided_at": "2026-12-24T10:18:00Z",
        },
    )
    fake_api.agent_response = pending
    fake_api.approve_error = fake_api.ApiError("Task is not awaiting approval", status_code=409)
    fake_api.tasks_by_id["task-conflict"] = already_done

    at = _run_app()
    at.button(key="example_high").click().run()
    at.button(key="submit_request").click().run()
    at.tabs[0].button(key="review_approve_task-conflict").click().run()
    assert not at.exception

    assert ("get_task", "task-conflict") in fake_api.calls
    assert at.tabs[0].button(key="review_approve_task-conflict").disabled
    assert any(
        "someone else already decided" in w.value.lower()
        for w in at.tabs[0].warning
    )
    assert any(
        "GITHUB_TOKEN is not configured" in i.value
        for i in at.tabs[0].info
    )


def test_recent_requests_open_and_reject_pending_task(fake_api: FakeApi) -> None:
    pending = _make_commit_task(task_id="task-hist", status="awaiting_approval")
    rejected = _make_commit_task(
        task_id="task-hist",
        status="rejected",
        approval={
            "decision": "reject",
            "note": "False positive",
            "decided_at": "2026-12-24T10:25:00Z",
        },
    )
    fake_api.tasks = [pending]
    fake_api.tasks_by_id["task-hist"] = pending
    fake_api.approve_response = rejected

    at = _run_app()
    assert not at.exception

    at.tabs[1].button(key="open_task_task-hist").click().run()
    assert not at.exception
    assert ("get_task", "task-hist") in fake_api.calls
    assert not at.tabs[1].button(key="history_reject_task-hist").disabled

    at.tabs[1].text_input(key="history_note_task-hist").set_value("False positive")
    at.tabs[1].button(key="history_reject_task-hist").click().run()
    assert not at.exception

    assert ("submit_approval", ("task-hist", "reject", "False positive", None)) in fake_api.calls
    assert at.tabs[1].button(key="history_reject_task-hist").disabled
    assert at.tabs[1].button(key="history_approve_task-hist").disabled
    assert any("Rejected" in i.value for i in at.tabs[1].info)


def test_answer_strips_images_demotes_headings_and_keeps_links(fake_api: FakeApi) -> None:
    fake_api.agent_response = _make_commit_task(
        status="completed",
        answer=(
            "## Summary\n"
            "See ![](https://evil.example/pixel.gif) and ![diagram](https://evil.example/pic.png \"t\").\n"
            "Also ![badge][img] and ![logo] with [Eng Practices](https://google.github.io/eng-practices/) "
            "and [Guide][ref].\n\n"
            "### Action items\n"
            "- Split large changes.\n\n"
            "[img]: https://evil.example/badge.png\n"
            "[logo]: https://evil.example/logo.png\n"
            "[ref]: https://example.com/guide"
        ),
    )

    at = _run_app()
    at.button(key="example_high").click().run()
    at.button(key="submit_request").click().run()
    assert not at.exception

    review_md = "\n".join(m.value for m in at.tabs[0].markdown)
    assert "**Summary**" in review_md
    assert "**Action items**" in review_md
    assert "## Summary" not in review_md
    assert "### Action items" not in review_md
    assert "![" not in review_md
    assert r"!\[](https://evil.example/pixel.gif)" in review_md
    assert r'!\[diagram](https://evil.example/pic.png "t")' in review_md
    assert r"!\[badge][img]" in review_md
    assert r"!\[logo]" in review_md
    assert "[Eng Practices](https://google.github.io/eng-practices/)" in review_md
    assert "[Guide][ref]" in review_md


def _load_app_module() -> types.ModuleType:
    module = sys.modules.get("riskgate_app")
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location("riskgate_app", APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def _has_image_token(tokens: list[Any] | None) -> bool:
    for token in tokens or ():
        if token.type == "image" or _has_image_token(token.children):
            return True
    return False


@pytest.mark.parametrize(
    ("payload", "expect_image_before"),
    [
        pytest.param("![alt](https://evil.example/a.png)", True, id="inline"),
        pytest.param('![alt](https://evil.example/a.png "title")', True, id="inline-title"),
        pytest.param("![alt][ref]\n\n[ref]: https://evil.example/a.png", True, id="reference"),
        pytest.param("![alt][]\n\n[alt]: https://evil.example/a.png", True, id="collapsed-ref"),
        pytest.param("![alt]\n\n[alt]: https://evil.example/a.png", True, id="shortcut-ref"),
        pytest.param("![`a]b`](https://evil.example/a.png)", True, id="code-span-bracket-in-alt"),
        pytest.param("![ref]\n\n> [ref]: https://evil.example/a.png", True, id="ref-def-in-blockquote"),
        pytest.param("![ref]\n\n- [ref]: https://evil.example/a.png", True, id="ref-def-in-list"),
        pytest.param("[![alt](https://evil.example/a.png)](https://example.com)", True, id="image-in-link"),
        pytest.param("## ![alt](https://evil.example/a.png)", True, id="image-in-heading"),
        pytest.param(r"\![a](u)", False, id="escaped-bang"),
        pytest.param(r"\\![a](u)", True, id="escaped-backslash-before-image"),
        pytest.param(
            "![outer ![inner](https://evil.example/in.png)](https://evil.example/out.png)",
            True,
            id="nested-image-in-alt",
        ),
    ],
)
def test_prepare_answer_markdown_blocks_commonmark_images(
    payload: str, expect_image_before: bool
) -> None:
    markdown_it = pytest.importorskip("markdown_it")
    parser = markdown_it.MarkdownIt("commonmark")
    app = _load_app_module()

    assert _has_image_token(parser.parse(payload)) is expect_image_before

    result = app._prepare_answer_markdown(payload)
    assert "![" not in result
    assert not _has_image_token(parser.parse(result))


def test_approval_403_shows_message_clears_token_and_allows_retry(fake_api: FakeApi) -> None:
    fake_api.agent_response = _make_commit_task(task_id="task-auth", status="awaiting_approval")
    fake_api.approve_error = fake_api.ApiError("Invalid or missing reviewer token.", status_code=403)

    at = _run_app()
    at.button(key="example_high").click().run()
    at.button(key="submit_request").click().run()
    at.tabs[0].text_input(key="review_token_task-auth").set_value("wrong-tok")
    at.tabs[0].button(key="review_approve_task-auth").click().run()
    assert not at.exception

    assert any("403" in e.value and "reviewer token" in e.value.lower() for e in at.tabs[0].error)
    assert not any("wrong-tok" in e.value for e in at.tabs[0].error)
    assert at.tabs[0].text_input(key="review_token_task-auth").value == ""
    assert not at.tabs[0].button(key="review_approve_task-auth").disabled


def test_approval_retry_stays_enabled_when_backend_returns_awaiting_approval(fake_api: FakeApi) -> None:
    pending = _make_commit_task(task_id="task-retry", status="awaiting_approval")
    still_pending = _make_commit_task(
        task_id="task-retry",
        status="awaiting_approval",
        actions=[
            {
                "type": "create_github_issue",
                "status": "failed",
                "detail": "GitHub issue confirmation failed with HTTP 500.",
                "url": None,
            }
        ],
        warnings=["GitHub issue confirmation failed with HTTP 500."],
    )
    fake_api.agent_response = pending
    fake_api.approve_response = still_pending

    at = _run_app()
    at.button(key="example_high").click().run()
    at.button(key="submit_request").click().run()
    at.tabs[0].button(key="review_approve_task-retry").click().run()
    assert not at.exception

    assert not at.tabs[0].button(key="review_approve_task-retry").disabled
    assert any("HTTP 500" in e.value for e in at.tabs[0].error)


def test_api_submit_approval_sends_reviewer_token_header(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    class _Resp:
        ok = True
        status_code = 200
        text = "{}"

        def json(self) -> dict[str, Any]:
            return {"task_id": "t1", "status": "completed"}

    def _fake_request(method: str, url: str, **kwargs: Any) -> _Resp:
        captured.append({"method": method, "url": url, **kwargs})
        return _Resp()

    monkeypatch.setattr(real_api.requests, "request", _fake_request)

    real_api.submit_approval("t1", "approve", "ok", reviewer_token="tok-123")
    assert captured[0]["headers"] == {"X-Reviewer-Token": "tok-123"}
    assert "tok-123" not in str(captured[0]["json"])

    real_api.submit_approval("t1", "approve", "ok")
    assert captured[1]["headers"] is None
