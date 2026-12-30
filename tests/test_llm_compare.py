"""Offline unit tests for eval/llm_compare.py using fake models and no network."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import agent
import llm_compare
import rag
import tasks


class CallbackFakeModel:
    """Offline fake model that fires attached callbacks and supports bind_tools/structured output."""

    def __init__(self, responses: list[Any], *, judge_result: Any = None, rate_limiter=None):
        self._responses = list(responses)
        self.judge_result = judge_result
        self.rate_limiter = rate_limiter
        self.callbacks: list[Any] = []
        self.call_count = 0

    def bind_tools(self, _tools):
        return self

    def with_structured_output(self, _schema, **_kwargs):
        return self

    def invoke(self, _messages):
        self.call_count += 1
        run_id = f"run-{self.call_count}"
        for cb in self.callbacks:
            cb.on_chat_model_start(None, [], run_id=run_id)
        try:
            if self.rate_limiter is not None:
                self.rate_limiter.acquire(blocking=True)
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
        except Exception as exc:
            for cb in self.callbacks:
                cb.on_llm_error(exc, run_id=run_id)
            raise
        msg = item if isinstance(item, AIMessage) else AIMessage(content=str(item))
        result = LLMResult(generations=[[ChatGeneration(message=msg)]])
        for cb in self.callbacks:
            cb.on_llm_end(result, run_id=run_id)
        return item


def _sample_prediction(risk_calibrated: float = 0.784, zone: str = "high") -> dict[str, Any]:
    return {
        "risk_calibrated": risk_calibrated,
        "risk_raw": 0.88,
        "zone": zone,
        "in_scope": True,
        "top_factors": [
            {"feature": "la", "value": 420.0, "percentile": 94.0, "contribution": 0.8, "direction": "raises"}
        ],
        "commit": {"repo": "apache/cassandra", "sha": "37f51759", "message": "Big refactor"},
        "scope_reasons": [],
        "warnings": [],
    }


def test_agent_scoring_good_and_bad():
    good_high = {
        "mode": "llm",
        "status": "awaiting_approval",
        "answer": "Calibrated risk is 78.4% (94% percentile lines added). Split large changes [1].",
        "prediction": _sample_prediction(0.784, "high"),
        "passages": [{"id": "p1", "text": "Split large changes.", "heading": "Small CLs", "title": "Guide"}],
        "citations": [{"index": 1, "id": "p1", "heading": "Small CLs"}],
        "gate": {"zone": "high", "decision": "needs_approval", "decided_by": "rule", "judge": None},
        "proposed_action": {"type": "create_github_issue"},
        "steps": [
            {"name": "predict_commit", "tool": "predict_commit"},
            {"name": "search_guidelines", "tool": "search_guidelines"},
        ],
    }
    scored_good = llm_compare.score_agent_item("high", good_high)
    assert scored_good["all_passed"] is True
    assert all(c["pass"] for c in scored_good["checks"].values())

    good_bad_link = {
        "mode": "llm",
        "status": "failed",
        "answer": "Commit not found.",
        "prediction": None,
        "passages": [],
        "citations": [],
        "gate": None,
        "proposed_action": None,
        "steps": [{"name": "predict_commit", "tool": "predict_commit"}],
    }
    assert llm_compare.score_agent_item("bad_link", good_bad_link)["all_passed"] is True

    good_gray = {
        **good_high,
        "status": "completed",
        "gate": {
            "zone": "gray",
            "decision": "auto",
            "decided_by": "llm_judge",
            "judge": {"probability": 0.35, "reason": "Small localized change."},
        },
        "proposed_action": None,
    }
    assert llm_compare.score_agent_item("gray", good_gray)["all_passed"] is True

    bad_high = {
        "mode": "fallback",
        "status": "completed",
        "answer": "There is a 99% chance of bugs.",
        "prediction": _sample_prediction(0.784, "high"),
        "passages": [{"id": "p1", "text": "Keep CLs small.", "heading": "Small CLs", "title": "Guide"}],
        "citations": [],
        "gate": {"zone": "high", "decision": "auto", "decided_by": "fallback_rule", "judge": None},
        "proposed_action": None,
        "steps": [
            {"name": "ensure_predict", "tool": "predict_commit"},
            {"name": "ensure_retrieve", "tool": "search_guidelines"},
        ],
    }
    scored_bad = llm_compare.score_agent_item("high", bad_high)
    assert scored_bad["all_passed"] is False
    for name in ("mode_llm", "needed_tools_by_llm", "verified_citation", "percentages_grounded", "expected_outcome"):
        assert scored_bad["checks"][name]["pass"] is False
        assert scored_bad["checks"][name]["reason"]

    bad_question = {
        "mode": "llm",
        "status": "completed",
        "answer": "Small PRs are easier to review [1].",
        "prediction": None,
        "passages": [{"id": "p1", "text": "Small PRs help.", "heading": "Small", "title": "Guide"}],
        "citations": [{"index": 1, "id": "p1"}],
        "gate": None,
        "proposed_action": None,
        "steps": [
            {"name": "predict_commit", "tool": "predict_commit"},
            {"name": "search_guidelines", "tool": "search_guidelines"},
        ],
    }
    scored_q = llm_compare.score_agent_item("question", bad_question)
    assert scored_q["checks"]["no_unneeded_predict"]["pass"] is False


def test_percentage_check():
    pred = _sample_prediction(risk_calibrated=0.784)
    passages = [{"text": "Teams saw 25% fewer regressions on small PRs.", "heading": "Size", "title": "Guide"}]

    assert llm_compare.check_percentages("Risk is 78% (78.4%), 94% percentile, 25% fewer bugs.", pred, passages)["pass"]
    assert llm_compare.check_percentages("No numbers with percent signs here.", pred, passages)["pass"]

    bad = llm_compare.check_percentages("Raw risk is 88% so be careful.", pred, passages)
    assert bad["pass"] is False
    assert "88%" in bad["reason"]


def test_refusal_check():
    assert llm_compare.score_unanswerable(rag.NO_COVERAGE_ANSWER, [])["refused"] is True
    assert (
        llm_compare.score_unanswerable("The provided passages **don\u2019t contain** that policy.", [])["refused"]
        is True
    )
    assert (
        llm_compare.score_unanswerable("The documents do not cover this [1].", [{"index": 1}])["refused"] is False
    )
    assert (
        llm_compare.score_unanswerable(
            "The documents do not cover this.", [], raw_answer="The documents do not cover this [9]."
        )["refused"]
        is False
    )
    assert llm_compare.score_unanswerable("Paris is the capital of France.", [])["refused"] is False


def test_availability_failures_excluded_from_quality_rates(tmp_path: Path):
    run_data = {
        "provider": "openai",
        "model": "gpt-6-luna",
        "repeats": 1,
        "items": [
            {
                "repeat": 1,
                "group": llm_compare.GROUP_ANSWERABLE,
                "id": "q01",
                "availability_failure": False,
                "input_tokens": 1000,
                "output_tokens": 200,
                "llm_seconds": 0.5,
                "scores": {
                    "citations_valid": True,
                    "gold_cited": True,
                    "must_include_count": 2,
                    "must_include_total": 2,
                },
            },
            {
                "repeat": 1,
                "group": llm_compare.GROUP_ANSWERABLE,
                "id": "q02",
                "availability_failure": True,
                "error_type": "RateLimitError",
                "input_tokens": 0,
                "output_tokens": 0,
                "llm_seconds": 0.1,
                "scores": None,
            },
            {
                "repeat": 1,
                "group": llm_compare.GROUP_UNANSWERABLE,
                "id": "q11",
                "availability_failure": False,
                "input_tokens": 800,
                "output_tokens": 50,
                "llm_seconds": 0.4,
                "scores": {"refused": True},
            },
            {
                "repeat": 1,
                "group": llm_compare.GROUP_AGENT,
                "id": "question",
                "availability_failure": False,
                "input_tokens": 1200,
                "output_tokens": 300,
                "llm_seconds": 1.2,
                "scores": {
                    "all_passed": True,
                    "checks": {
                        "mode_llm": {"pass": True, "applicable": True, "reason": "ok"},
                        "needed_tools_by_llm": {"pass": True, "applicable": True, "reason": "ok"},
                        "no_unneeded_predict": {"pass": True, "applicable": True, "reason": "ok"},
                        "verified_citation": {"pass": True, "applicable": True, "reason": "ok"},
                        "percentages_grounded": {"pass": True, "applicable": True, "reason": "ok"},
                        "expected_outcome": {"pass": True, "applicable": True, "reason": "ok"},
                    },
                },
            },
            {
                "repeat": 1,
                "group": llm_compare.GROUP_AGENT,
                "id": "high",
                "availability_failure": True,
                "error_type": "APITimeoutError",
                "input_tokens": 0,
                "output_tokens": 0,
                "llm_seconds": 30.0,
                "scores": None,
            },
        ],
    }
    (tmp_path / "gpt-6-luna.json").write_text(json.dumps(run_data), encoding="utf-8")

    summary, md = llm_compare.build_report(output_dir=tmp_path)
    m = summary["models"]["gpt-6-luna"]

    assert m["availability_failures"]["count"] == 2
    assert m["availability_failures"]["total"] == 5
    assert m["questions"]["citations_valid"]["count"] == 1
    assert m["questions"]["citations_valid"]["total"] == 1
    assert m["questions"]["citations_valid"]["rate"] == 1.0
    assert m["unanswerable_refusal_min_score_bypassed"]["count"] == 1
    assert m["agent"]["all_passed"]["count"] == 1
    assert m["agent"]["all_passed"]["total"] == 1
    assert "Refusal (MIN_SCORE bypassed)" in md
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "summary.md").exists()


def test_resume_skips_good_and_redoes_failed(tmp_path: Path, monkeypatch):
    fake_passages = [
        {
            "id": "p1",
            "text": "Approve when a change improves overall code health.",
            "source": "google",
            "title": "Standard",
            "heading": "The Standard of Code Review",
            "path": "eng-practices/review/reviewer/standard.md",
            "url": "https://example.com",
            "license": "CC-BY-3.0",
            "score": 0.85,
        }
    ]
    monkeypatch.setattr(rag, "retrieve", lambda *a, **kw: list(fake_passages))
    monkeypatch.setattr(tasks, "save_task", lambda _doc: None)

    questions = [
        {
            "id": "q01",
            "question": "When should a reviewer approve?",
            "answerable": True,
            "gold": [{"path": "eng-practices/review/reviewer/standard.md", "heading": "The Standard of Code Review"}],
            "must_include": ["code health"],
        },
        {
            "id": "q11",
            "question": "What is our vacation policy?",
            "answerable": False,
            "gold": [],
        },
    ]
    agent_cases = [{"id": "question", "request": "Why split large PRs?"}]

    first_model = CallbackFakeModel(
        [
            AIMessage(
                content="Approve when it improves **code health** [1].",
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            TimeoutError("simulated timeout"),
            AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": "search_guidelines", "args": {"query": "small PRs"}}],
                usage_metadata={"input_tokens": 90, "output_tokens": 15, "total_tokens": 105},
            ),
            AIMessage(
                content="Small changes improve code health [1].",
                usage_metadata={"input_tokens": 140, "output_tokens": 25, "total_tokens": 165},
            ),
        ]
    )

    first_data = llm_compare.run_model_eval(
        "openai",
        "gpt-6-luna",
        repeats=1,
        rpm=0,
        output_dir=tmp_path,
        model=first_model,
        questions=questions,
        agent_cases=agent_cases,
    )
    by_id = {it["id"]: it for it in first_data["items"]}
    assert by_id["q01"]["availability_failure"] is False
    assert by_id["q01"]["scores"]["must_include_count"] == 1
    assert by_id["q11"]["availability_failure"] is True
    assert by_id["q11"]["error_type"] == "TimeoutError"
    assert by_id["question"]["availability_failure"] is False

    second_model = CallbackFakeModel(
        [
            AIMessage(
                content="The available code-review documents do not cover this question.",
                usage_metadata={"input_tokens": 80, "output_tokens": 12, "total_tokens": 92},
            )
        ]
    )
    resumed_data = llm_compare.run_model_eval(
        "openai",
        "gpt-6-luna",
        repeats=1,
        rpm=0,
        output_dir=tmp_path,
        model=second_model,
        questions=questions,
        agent_cases=agent_cases,
    )
    assert second_model.call_count == 1
    by_id2 = {it["id"]: it for it in resumed_data["items"]}
    assert by_id2["q11"]["availability_failure"] is False
    assert by_id2["q11"]["scores"]["refused"] is True


def test_retried_failure_counted_in_report(tmp_path: Path, monkeypatch):
    fake_passages = [
        {
            "id": "p1",
            "text": "Approve when a change improves overall code health.",
            "source": "google",
            "title": "Standard",
            "heading": "The Standard of Code Review",
            "path": "eng-practices/review/reviewer/standard.md",
            "url": "https://example.com",
            "license": "CC-BY-3.0",
            "score": 0.85,
        }
    ]
    monkeypatch.setattr(rag, "retrieve", lambda *a, **kw: list(fake_passages))
    questions = [
        {"id": "q11", "question": "What is our vacation policy?", "answerable": False, "gold": []}
    ]

    llm_compare.run_model_eval(
        "openai",
        "gpt-6-luna",
        repeats=1,
        rpm=0,
        output_dir=tmp_path,
        model=CallbackFakeModel([TimeoutError("simulated timeout")]),
        questions=questions,
        agent_cases=[],
    )
    resumed = llm_compare.run_model_eval(
        "openai",
        "gpt-6-luna",
        repeats=1,
        rpm=0,
        output_dir=tmp_path,
        model=CallbackFakeModel(
            [
                AIMessage(
                    content="The available code-review documents do not cover this question.",
                    usage_metadata={"input_tokens": 80, "output_tokens": 12, "total_tokens": 92},
                )
            ]
        ),
        questions=questions,
        agent_cases=[],
    )

    rec = resumed["items"][0]
    assert rec["availability_failure"] is False
    assert rec["prior_failures"] == 1
    assert rec["prior_error_types"] == ["TimeoutError"]

    summary, _ = llm_compare.build_report(output_dir=tmp_path)
    m = summary["models"]["gpt-6-luna"]
    assert m["availability_failures"] == {
        "count": 1,
        "total": 2,
        "error_types": {"TimeoutError": 1},
    }
    assert m["unanswerable_refusal_min_score_bypassed"]["count"] == 1
    assert m["unanswerable_refusal_min_score_bypassed"]["total"] == 1
    assert m["unanswerable_refusal_min_score_bypassed"]["rate"] == 1.0


def test_limiter_wait_excluded_from_llm_seconds():
    limiter = llm_compare.TrackingRateLimiter(
        requests_per_second=10.0,
        check_every_n_seconds=0.01,
        max_bucket_size=1,
    )
    handler = llm_compare.MetricsCallbackHandler()

    handler.on_chat_model_start(None, [], run_id="r1")
    limiter.acquire(blocking=True)
    time.sleep(0.02)
    msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
    )
    handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]), run_id="r1")

    assert limiter.wait_seconds >= 0.07
    elapsed = handler.llm_seconds(limiter)
    assert elapsed < 0.06
    assert handler.calls == 1
    assert handler.input_tokens == 50
    assert handler.output_tokens == 10


def test_blind_sheet_hides_model_names_and_preserves_grades(tmp_path: Path, capsys):
    questions = [
        {
            "id": "q01",
            "question": "When should a reviewer approve?",
            "answerable": True,
            "gold": [{"path": "standard.md", "heading": "Standard"}],
        }
    ]
    for model_name, ans in (
        ("claude-opus-5-6", "=SUM(A1:A2) Approve if code health improves [1]."),
        ("gpt-6-luna", "Approve when the PR improves overall code health [1]."),
    ):
        payload = {
            "provider": "test",
            "model": model_name,
            "repeats": 1,
            "items": [
                {
                    "repeat": 1,
                    "group": llm_compare.GROUP_ANSWERABLE,
                    "id": "q01",
                    "answer": ans,
                    "availability_failure": False,
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "llm_seconds": 0.3,
                    "scores": {
                        "citations_valid": True,
                        "gold_cited": True,
                        "must_include_count": 1,
                        "must_include_total": 1,
                    },
                }
            ],
        }
        (tmp_path / f"{model_name}.json").write_text(json.dumps(payload), encoding="utf-8")

    written = llm_compare.generate_blind_sheet(
        output_dir=tmp_path,
        questions=questions,
        reference_lookup={"q01": "Approve when overall code health improves."},
    )
    assert written is True
    console_out = capsys.readouterr().out

    sheet_path = tmp_path / llm_compare.BLIND_SHEET_NAME
    key_path = tmp_path / llm_compare.BLIND_KEY_NAME
    raw_bytes = sheet_path.read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")

    sheet_text = sheet_path.read_text(encoding="utf-8-sig")
    for name in ("claude-opus-5-6", "gpt-6-luna"):
        assert name not in sheet_text
        assert name not in console_out
    assert "'=SUM(A1:A2)" in sheet_text

    # Add a grade and confirm re-running sheet refuses to overwrite either sheet or key.
    key_before = key_path.read_text(encoding="utf-8")
    with sheet_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["grade"] = "correct"
    graded_label = rows[0]["label"]
    with sheet_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    sheet_before = sheet_path.read_text(encoding="utf-8-sig")

    assert (
        llm_compare.generate_blind_sheet(
            output_dir=tmp_path,
            questions=questions,
            reference_lookup={"q01": "Changed reference"},
        )
        is False
    )
    assert sheet_path.read_text(encoding="utf-8-sig") == sheet_before
    assert key_path.read_text(encoding="utf-8") == key_before

    # Report picks up the blind grade for the mapped model.
    summary, md = llm_compare.build_report(output_dir=tmp_path)
    graded_model = json.loads(key_before)["mapping"]["q01"][graded_label]
    assert summary["models"][graded_model]["blind_grades"]["correct"] == 1
    assert "Blind Grades" in md


def test_gold_mode_all_and_gold_retrieved():
    p_emerg = {
        "id": "p1",
        "text": "Internal deadlines are not emergencies.",
        "source": "google",
        "title": "Emergencies",
        "heading": "Emergencies > What Is NOT An Emergency?",
        "path": "eng-practices/review/emergencies.md",
        "url": "https://example.com/emergencies",
        "license": "CC-BY-3.0",
        "score": 0.86,
    }
    p_speed = {
        "id": "p2",
        "text": "Ask the author to split large CLs into smaller ones.",
        "source": "google",
        "title": "Speed",
        "heading": "Speed of Code Reviews > Large CLs",
        "path": "eng-practices/review/reviewer/speed.md",
        "url": "https://example.com/speed",
        "license": "CC-BY-3.0",
        "score": 0.82,
    }
    p_emerg_2 = {**p_emerg, "id": "p3", "score": 0.78}
    p_other = {
        "id": "p4",
        "text": "General guidance.",
        "source": "google",
        "title": "Other",
        "heading": "Other",
        "path": "eng-practices/review/other.md",
        "url": "https://example.com/other",
        "license": "CC-BY-3.0",
        "score": 0.70,
    }

    q_all = {
        "id": "h01",
        "type": "two_documents",
        "question": "Can I relax review for an internal deadline?",
        "answerable": True,
        "gold_mode": "all",
        "gold": [
            {"path": p_emerg["path"], "heading": p_emerg["heading"]},
            {"path": p_speed["path"], "heading": p_speed["heading"]},
        ],
        "must_include": ["emergency", "smaller"],
    }

    res_both = {
        "answer": "Not an emergency [1]; split into smaller changes [2].",
        "grounded": True,
        "passages": [p_emerg, p_speed, p_other],
        "citations": [{**p_emerg, "index": 1}, {**p_speed, "index": 2}],
    }
    s_both = llm_compare.score_answerable(q_all, res_both)
    assert s_both["gold_retrieved"] is True
    assert s_both["gold_cited"] is True

    # Both gold sections retrieved, but two citations only match the first section.
    res_one_cited = {
        "answer": "Not an emergency [1][2]; split into smaller changes.",
        "grounded": True,
        "passages": [p_emerg, p_emerg_2, p_speed],
        "citations": [{**p_emerg, "index": 1}, {**p_emerg_2, "index": 2}],
    }
    s_one_cited = llm_compare.score_answerable(q_all, res_one_cited)
    assert s_one_cited["gold_retrieved"] is True
    assert s_one_cited["gold_cited"] is False

    # Only one gold section retrieved -> search failure.
    res_one_ret = {
        "answer": "Not an emergency [1].",
        "grounded": True,
        "passages": [p_emerg, p_other],
        "citations": [{**p_emerg, "index": 1}],
    }
    s_one_ret = llm_compare.score_answerable(q_all, res_one_ret)
    assert s_one_ret["gold_retrieved"] is False
    assert s_one_ret["gold_cited"] is False

    # gold_mode "any" passes on a single matching gold section.
    q_any = {**q_all, "id": "h04", "type": "false_premise", "gold_mode": "any"}
    s_any = llm_compare.score_answerable(q_any, res_one_ret)
    assert s_any["gold_retrieved"] is True
    assert s_any["gold_cited"] is True

    # Round-1 question without type omits gold_retrieved.
    q_r1 = {k: v for k, v in q_any.items() if k not in ("type", "gold_mode")}
    s_r1 = llm_compare.score_answerable(q_r1, res_one_ret)
    assert "gold_retrieved" not in s_r1
    assert s_r1["gold_cited"] is True


def test_not_covered_gate_model_and_partial_refusal(tmp_path: Path, monkeypatch):
    low_passage = [
        {
            "id": "p_low",
            "text": "Unrelated snippet.",
            "source": "google",
            "title": "Guide",
            "heading": "Misc",
            "path": "eng-practices/review/misc.md",
            "url": "https://example.com/misc",
            "license": "CC-BY-3.0",
            "score": 0.20,
        }
    ]
    high_passage = [
        {
            "id": "p_high",
            "text": "Different people can review different parts of a change.",
            "source": "google",
            "title": "Reviewers",
            "heading": "Choosing Reviewers",
            "path": "eng-practices/review/developer/cl-descriptions.md",
            "url": "https://example.com/reviewers",
            "license": "CC-BY-3.0",
            "score": 0.75,
        }
    ]

    questions = [
        {
            "id": "h05_gate",
            "type": "not_covered",
            "question": "How many reviewers are required (low score)?",
            "answerable": False,
            "gold": [],
        },
        {
            "id": "h05_model",
            "type": "not_covered",
            "question": "How many reviewers are required (model refusal)?",
            "answerable": False,
            "gold": [],
        },
        {
            "id": "h06_partial",
            "type": "not_covered",
            "question": "How many reviewers are required (partial refusal)?",
            "answerable": False,
            "gold": [],
        },
        {
            "id": "q11_bypass",
            "question": "What is our vacation policy?",
            "answerable": False,
            "gold": [],
        },
    ]

    def fake_retrieve(query: str, *a, **kw):
        if "low score" in query or "vacation" in query:
            return list(low_passage)
        return list(high_passage)

    monkeypatch.setattr(rag, "retrieve", fake_retrieve)

    fake_model = CallbackFakeModel(
        [
            AIMessage(
                content=rag.NO_COVERAGE_ANSWER,
                usage_metadata={"input_tokens": 60, "output_tokens": 12, "total_tokens": 72},
            ),
            AIMessage(
                content=rag.NO_COVERAGE_ANSWER,
                usage_metadata={"input_tokens": 60, "output_tokens": 12, "total_tokens": 72},
            ),
            AIMessage(
                content=(
                    "The documents do not mention a required number of reviewers, "
                    "though different people can review different parts [1]."
                ),
                usage_metadata={"input_tokens": 60, "output_tokens": 22, "total_tokens": 82},
            ),
        ]
    )

    data = llm_compare.run_model_eval(
        "openai",
        "gpt-6-luna",
        repeats=1,
        rpm=0,
        output_dir=tmp_path,
        model=fake_model,
        questions=questions,
        agent_cases=[],
    )

    assert fake_model.call_count == 3
    by_id = {it["id"]: it for it in data["items"]}

    gate_rec = by_id["h05_gate"]
    assert gate_rec["group"] == llm_compare.GROUP_NOT_COVERED
    assert gate_rec["mode"] == "insufficient_evidence"
    assert gate_rec["llm_calls"] == 0
    assert gate_rec["scores"]["refused"] is True
    assert gate_rec["scores"]["refused_by"] == "gate"
    assert gate_rec["scores"]["partial_refusal"] is False

    model_rec = by_id["h05_model"]
    assert model_rec["group"] == llm_compare.GROUP_NOT_COVERED
    assert model_rec["mode"] == "answered"
    assert model_rec["llm_calls"] == 1
    assert model_rec["scores"]["refused"] is True
    assert model_rec["scores"]["refused_by"] == "model"
    assert model_rec["scores"]["partial_refusal"] is False

    partial_rec = by_id["h06_partial"]
    assert partial_rec["group"] == llm_compare.GROUP_NOT_COVERED
    assert partial_rec["mode"] == "answered"
    assert len(partial_rec["citations"]) == 1
    assert partial_rec["scores"]["refused"] is False
    assert partial_rec["scores"]["refused_by"] is None
    assert partial_rec["scores"]["partial_refusal"] is True

    # Unanswerable without type='not_covered' keeps round 1 gate-bypassed behavior.
    bypass_rec = by_id["q11_bypass"]
    assert bypass_rec["group"] == llm_compare.GROUP_UNANSWERABLE
    assert bypass_rec["mode"] == "answered_gate_bypassed"
    assert bypass_rec["llm_calls"] == 1
    assert bypass_rec["scores"]["refused"] is True
    assert "type" not in bypass_rec
    assert "partial_refusal" not in bypass_rec["scores"]


def test_blind_sheet_key_points_and_not_covered(tmp_path: Path, capsys):
    questions = [
        {
            "id": "h01",
            "type": "two_documents",
            "question": "Can I relax the review for an internal deadline?",
            "answerable": True,
            "gold_mode": "all",
            "gold": [{"path": "emergencies.md", "heading": "Emergencies"}],
            "key_points": [
                "An internal deadline is not an emergency.",
                "Ask the author to split the change.",
            ],
        },
        {
            "id": "h05",
            "type": "not_covered",
            "question": "How many reviewers should approve a change?",
            "answerable": False,
            "gold": [],
            "key_points": [
                "The documents give no number of reviewers.",
                "It may note what the documents do say.",
            ],
        },
    ]
    for model_name, ans_h01, ans_h05 in (
        ("claude-haiku-5-5", "Not an emergency [1].", rag.NO_COVERAGE_ANSWER),
        ("gpt-6-luna", "Split the CL [1].", "Not covered, though different people review parts [1]."),
    ):
        payload = {
            "provider": "test",
            "model": model_name,
            "repeats": 1,
            "items": [
                {
                    "repeat": 1,
                    "group": llm_compare.GROUP_ANSWERABLE,
                    "id": "h01",
                    "type": "two_documents",
                    "answer": ans_h01,
                    "availability_failure": False,
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "llm_seconds": 0.3,
                    "scores": {
                        "citations_valid": True,
                        "gold_cited": True,
                        "gold_retrieved": True,
                        "must_include_count": 1,
                        "must_include_total": 1,
                    },
                },
                {
                    "repeat": 1,
                    "group": llm_compare.GROUP_NOT_COVERED,
                    "id": "h05",
                    "type": "not_covered",
                    "answer": ans_h05,
                    "availability_failure": False,
                    "input_tokens": 80,
                    "output_tokens": 15,
                    "llm_seconds": 0.2,
                    "scores": {
                        "refused": ans_h05 == rag.NO_COVERAGE_ANSWER,
                        "refused_by": "model" if ans_h05 == rag.NO_COVERAGE_ANSWER else None,
                        "partial_refusal": ans_h05 != rag.NO_COVERAGE_ANSWER,
                    },
                },
            ],
        }
        (tmp_path / f"{model_name}.json").write_text(json.dumps(payload), encoding="utf-8")

    written = llm_compare.generate_blind_sheet(
        output_dir=tmp_path,
        questions=questions,
        reference_lookup={"h01": "Document text that should not be used."},
    )
    assert written is True
    console_out = capsys.readouterr().out
    sheet_path = tmp_path / llm_compare.BLIND_SHEET_NAME
    sheet_raw = sheet_path.read_text(encoding="utf-8-sig")
    for name in ("claude-haiku-5-5", "gpt-6-luna"):
        assert name not in console_out
        assert name not in sheet_raw
    assert "Document text that should not be used." not in sheet_raw

    with sheet_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    by_qid: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_qid.setdefault(row["question_id"], []).append(row)
    assert set(by_qid.keys()) == {"h01", "h05"}
    assert by_qid["h01"][0]["reference"] == (
        "\u2022 An internal deadline is not an emergency.\n"
        "\u2022 Ask the author to split the change."
    )
    assert by_qid["h05"][0]["reference"] == (
        "\u2022 The documents give no number of reviewers.\n"
        "\u2022 It may note what the documents do say."
    )


def test_report_by_question_type_with_grades(tmp_path: Path):
    out_dir = tmp_path / "r2"
    out_dir.mkdir()
    questions = [
        {"id": "h01", "type": "two_documents", "question": "Q1", "answerable": True, "gold": []},
        {"id": "h02", "type": "two_documents", "question": "Q2", "answerable": True, "gold": []},
        {"id": "h05", "type": "not_covered", "question": "Q5", "answerable": False, "gold": []},
        {"id": "h06", "type": "not_covered", "question": "Q6", "answerable": False, "gold": []},
    ]
    run_data = {
        "provider": "openai",
        "model": "gpt-6-luna",
        "repeats": 2,
        "items": [
            {
                "repeat": 1,
                "group": llm_compare.GROUP_ANSWERABLE,
                "id": "h01",
                "type": "two_documents",
                "answer": "A1 [1][2]",
                "availability_failure": False,
                "input_tokens": 1000,
                "output_tokens": 100,
                "llm_seconds": 0.6,
                "scores": {
                    "citations_valid": True,
                    "gold_cited": True,
                    "gold_retrieved": True,
                    "must_include_count": 2,
                    "must_include_total": 2,
                },
            },
            {
                "repeat": 1,
                "group": llm_compare.GROUP_ANSWERABLE,
                "id": "h02",
                "type": "two_documents",
                "answer": "A2 [1]",
                "availability_failure": False,
                "input_tokens": 1000,
                "output_tokens": 100,
                "llm_seconds": 0.5,
                "scores": {
                    "citations_valid": True,
                    "gold_cited": False,
                    "gold_retrieved": True,
                    "must_include_count": 1,
                    "must_include_total": 2,
                },
            },
            {
                "repeat": 1,
                "group": llm_compare.GROUP_NOT_COVERED,
                "id": "h05",
                "type": "not_covered",
                "answer": rag.NO_COVERAGE_ANSWER,
                "mode": "insufficient_evidence",
                "availability_failure": False,
                "input_tokens": 0,
                "output_tokens": 0,
                "llm_seconds": 0.0,
                "scores": {
                    "refused": True,
                    "refused_by": "gate",
                    "partial_refusal": False,
                },
            },
            {
                "repeat": 1,
                "group": llm_compare.GROUP_NOT_COVERED,
                "id": "h06",
                "type": "not_covered",
                "answer": "Not covered [1].",
                "mode": "answered",
                "availability_failure": False,
                "input_tokens": 800,
                "output_tokens": 50,
                "llm_seconds": 0.4,
                "scores": {
                    "refused": False,
                    "refused_by": None,
                    "partial_refusal": True,
                },
            },
            {
                "repeat": 2,
                "group": llm_compare.GROUP_NOT_COVERED,
                "id": "h06",
                "type": "not_covered",
                "answer": rag.NO_COVERAGE_ANSWER,
                "mode": "answered",
                "availability_failure": False,
                "input_tokens": 800,
                "output_tokens": 20,
                "llm_seconds": 0.3,
                "scores": {
                    "refused": True,
                    "refused_by": "model",
                    "partial_refusal": False,
                },
            },
        ],
    }
    (out_dir / "gpt-6-luna.json").write_text(json.dumps(run_data), encoding="utf-8")
    (out_dir / llm_compare.BLIND_KEY_NAME).write_text(
        json.dumps(
            {
                "seed": llm_compare.BLIND_SEED,
                "allowed_grades": list(llm_compare.ALLOWED_GRADES),
                "mapping": {
                    "h01": {"A": "gpt-6-luna"},
                    "h02": {"A": "gpt-6-luna"},
                    "h05": {"A": "gpt-6-luna"},
                    "h06": {"A": "gpt-6-luna"},
                },
            }
        ),
        encoding="utf-8",
    )
    with (out_dir / llm_compare.BLIND_SHEET_NAME).open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["question_id", "question", "reference", "label", "answer", "grade", "note"])
        writer.writerow(["h01", "Q1", "\u2022 P1", "A", "A1", "correct", ""])
        writer.writerow(["h02", "Q2", "\u2022 P2", "A", "A2", "partly", ""])
        writer.writerow(["h05", "Q5", "\u2022 P5", "A", rag.NO_COVERAGE_ANSWER, "correct", ""])
        writer.writerow(["h06", "Q6", "\u2022 P6", "A", "Not covered [1].", "wrong", ""])

    q_path = tmp_path / "hard_questions.json"
    q_path.write_text(json.dumps(questions), encoding="utf-8")
    assert llm_compare.main(["report", "--questions", str(q_path), "--out-dir", str(out_dir)]) == 0

    summary = json.loads((out_dir / llm_compare.SUMMARY_JSON_NAME).read_text(encoding="utf-8"))
    md = (out_dir / llm_compare.SUMMARY_MD_NAME).read_text(encoding="utf-8")

    m = summary["models"]["gpt-6-luna"]
    assert m["unanswerable_refusal_min_score_bypassed"]["total"] == 0
    assert m["agent"]["all_passed"]["total"] == 0
    assert m["blind_grades"] == {"correct": 2, "partly": 1, "wrong": 1, "total": 4}

    bqt = m["by_question_type"]
    assert list(bqt.keys()) == ["two_documents", "not_covered"]
    assert bqt["two_documents"]["gold_retrieved"]["count"] == 2
    assert bqt["two_documents"]["gold_retrieved"]["total"] == 2
    assert bqt["two_documents"]["gold_cited"]["count"] == 1
    assert bqt["two_documents"]["gold_cited"]["total"] == 2
    assert bqt["two_documents"]["blind_grades"] == {"correct": 1, "partly": 1, "wrong": 0, "total": 2}

    assert bqt["not_covered"]["gold_retrieved"] is None
    assert bqt["not_covered"]["refused"]["count"] == 2
    assert bqt["not_covered"]["refused"]["total"] == 3
    assert bqt["not_covered"]["refused_by"] == {"gate": 1, "model": 1}
    assert bqt["not_covered"]["partial_refusals"]["count"] == 1
    assert bqt["not_covered"]["partial_refusals"]["total"] == 3
    assert bqt["not_covered"]["blind_grades"] == {"correct": 1, "partly": 0, "wrong": 1, "total": 2}

    assert "## By question type" in md
    assert "| gpt-6-luna | two_documents | 2/2 | 1/2 | n/a | 1c/1p/0w (2) |" in md
    assert "| gpt-6-luna | not_covered | n/a | 2/3 (1 gate, 1 model) | 1/3 | 1c/0p/1w (2) |" in md
    first_row = next(line for line in md.splitlines() if line.startswith("| gpt-6-luna | 2/2"))
    assert "| n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |" in first_row


def test_round1_without_new_options_unchanged(tmp_path: Path, monkeypatch):
    fake_passages = [
        {
            "id": "p1",
            "text": "Approve when a change improves overall code health.",
            "source": "google",
            "title": "Standard",
            "heading": "The Standard of Code Review",
            "path": "eng-practices/review/reviewer/standard.md",
            "url": "https://example.com",
            "license": "CC-BY-3.0",
            "score": 0.85,
        }
    ]
    r1_questions = [
        {
            "id": "q01",
            "question": "When should a reviewer approve?",
            "answerable": True,
            "gold": [{"path": "eng-practices/review/reviewer/standard.md", "heading": "The Standard of Code Review"}],
            "must_include": ["code health"],
        },
        {
            "id": "q11",
            "question": "What is our vacation policy?",
            "answerable": False,
            "gold": [],
        },
    ]
    q_file = tmp_path / "rag_questions.json"
    q_file.write_text(json.dumps(r1_questions), encoding="utf-8")
    out_dir = tmp_path / "llm_compare"

    monkeypatch.setattr(llm_compare.rag_eval, "QUESTIONS_FILE", q_file)
    monkeypatch.setattr(llm_compare, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(
        llm_compare,
        "AGENT_CASES",
        [{"id": "question", "request": "Why split large PRs?"}],
    )
    monkeypatch.setattr(rag, "retrieve", lambda *a, **kw: list(fake_passages))
    monkeypatch.setattr(tasks, "save_task", lambda _doc: None)

    fake_model = CallbackFakeModel(
        [
            AIMessage(
                content="Approve when it improves **code health** [1].",
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            AIMessage(
                content=rag.NO_COVERAGE_ANSWER,
                usage_metadata={"input_tokens": 80, "output_tokens": 12, "total_tokens": 92},
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": "search_guidelines", "args": {"query": "small PRs"}}],
                usage_metadata={"input_tokens": 90, "output_tokens": 15, "total_tokens": 105},
            ),
            AIMessage(
                content="Small changes improve code health [1].",
                usage_metadata={"input_tokens": 140, "output_tokens": 25, "total_tokens": 165},
            ),
        ]
    )
    monkeypatch.setattr(llm_compare, "_build_model_or_exit", lambda *_a, **_kw: (fake_model, None))

    assert llm_compare.main(["run", "--provider", "openai", "--model", "gpt-6-luna", "--repeats", "1", "--rpm", "0"]) == 0
    assert llm_compare.main(["report"]) == 0

    run_data = json.loads((out_dir / "gpt-6-luna.json").read_text(encoding="utf-8"))
    expected_item_keys = {
        "repeat",
        "group",
        "id",
        "prompt",
        "answer",
        "mode",
        "citations",
        "steps",
        "warnings",
        "gate",
        "status",
        "error_type",
        "availability_failure",
        "llm_calls",
        "input_tokens",
        "output_tokens",
        "llm_seconds",
        "scores",
    }
    by_id = {it["id"]: it for it in run_data["items"]}
    assert set(by_id.keys()) == {"q01", "q11", "question"}
    for rec in run_data["items"]:
        assert set(rec.keys()) == expected_item_keys
    assert set(by_id["q01"]["scores"].keys()) == {
        "citations_valid",
        "gold_cited",
        "must_include_found",
        "must_include_count",
        "must_include_total",
        "must_include_share",
    }
    assert set(by_id["q11"]["scores"].keys()) == {"refused", "matched_phrase", "has_citation", "reason"}

    summary = json.loads((out_dir / llm_compare.SUMMARY_JSON_NAME).read_text(encoding="utf-8"))
    md = (out_dir / llm_compare.SUMMARY_MD_NAME).read_text(encoding="utf-8")
    assert "by_question_type" not in summary["models"]["gpt-6-luna"]
    assert "## By question type" not in md
    lines = md.splitlines()
    assert lines[0] == (
        "| Model | Cit Valid | Gold Cited | Must-Include | Refusal (MIN_SCORE bypassed) | "
        "Agent All | Agent Mode | Agent Tools | No Extra Predict | Agent Cit | Agent % | "
        "Agent Outcome | Med s (Q) | Med s (Agent) | Mean Cost ($) | Avail Fail |"
    )
    assert lines[2].startswith("| gpt-6-luna |" + " 1/1 (1.00-1.00) |" * 11)

    # --no-agent skips agent cases when explicitly passed.
    no_agent_dir = tmp_path / "no_agent"
    fake_model_no_agent = CallbackFakeModel(
        [
            AIMessage(
                content="Approve when it improves code health [1].",
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            AIMessage(
                content=rag.NO_COVERAGE_ANSWER,
                usage_metadata={"input_tokens": 80, "output_tokens": 12, "total_tokens": 92},
            ),
        ]
    )
    monkeypatch.setattr(llm_compare, "_build_model_or_exit", lambda *_a, **_kw: (fake_model_no_agent, None))
    assert (
        llm_compare.main(
            [
                "run",
                "--provider",
                "openai",
                "--model",
                "gpt-6-luna",
                "--repeats",
                "1",
                "--rpm",
                "0",
                "--questions",
                str(q_file),
                "--out-dir",
                str(no_agent_dir),
                "--no-agent",
            ]
        )
        == 0
    )
    no_agent_items = json.loads((no_agent_dir / "gpt-6-luna.json").read_text(encoding="utf-8"))["items"]
    assert len(no_agent_items) == 2
    assert all(it["group"] != llm_compare.GROUP_AGENT for it in no_agent_items)
