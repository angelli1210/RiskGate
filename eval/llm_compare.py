"""Compare hosted LLMs on RiskGate RAG questions and agent workflows."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
for _path in (str(BACKEND_DIR), str(EVAL_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import chromadb
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.rate_limiters import InMemoryRateLimiter

import agent
import llm
import rag
import rag_eval
import rag_index

OUTPUT_DIR = EVAL_DIR / "llm_compare"
BLIND_SHEET_NAME = "blind_sheet.csv"
BLIND_KEY_NAME = "blind_key.json"
SUMMARY_JSON_NAME = "summary.json"
SUMMARY_MD_NAME = "summary.md"
RESERVED_JSON_FILES = frozenset({BLIND_KEY_NAME, SUMMARY_JSON_NAME})

BLIND_SEED = 20261226
REFERENCE_MAX_CHARS = 900
ALLOWED_GRADES = ("correct", "partly", "wrong")

GROUP_ANSWERABLE = "rag_answerable"
GROUP_UNANSWERABLE = "rag_unanswerable_gate_bypassed"
GROUP_NOT_COVERED = "rag_not_covered"
GROUP_AGENT = "agent"

PRICE_TABLE_NOTE = "checked 2026-12-26, standard paid rate"
# USD per 1,000,000 tokens: (input_usd, output_usd)
MODEL_PRICES_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-6-luna": (0.10, 0.50),
    "claude-opus-5-6": (4.00, 20.00),
}

LOW_COMMIT_URL = "https://github.com/apache/kafka/commit/6eacc0de303e4d29e083b89c1f53615c1dfa291e"
GRAY_COMMIT_URL = "https://github.com/apache/hbase/commit/05c1309b3c4ef5eb2634a84339f608fc4e694318"
HIGH_COMMIT_URL = "https://github.com/apache/cassandra/commit/37f5175935a37ce2c005335c2f486efb827b6eba"
BAD_COMMIT_URL = "https://github.com/apache/kafka/commit/0000000000000000000000000000000000000000"

AGENT_CASES: list[dict[str, str]] = [
    {"id": "low", "request": f"Is this commit safe? {LOW_COMMIT_URL}"},
    {"id": "gray", "request": GRAY_COMMIT_URL},
    {"id": "high", "request": f"Please review {HIGH_COMMIT_URL}"},
    {"id": "question", "request": "Why should I split a big change into smaller pull requests?"},
    {"id": "off_topic", "request": "What is the capital of France?"},
    {"id": "bad_link", "request": BAD_COMMIT_URL},
    {"id": "two_links", "request": f"{HIGH_COMMIT_URL} and {LOW_COMMIT_URL}"},
]

_REQUIRED_TOOLS: dict[str, tuple[str, ...]] = {
    "low": ("predict_commit", "search_guidelines"),
    "gray": ("predict_commit", "search_guidelines"),
    "high": ("predict_commit", "search_guidelines"),
    "two_links": ("predict_commit", "search_guidelines"),
    "question": ("search_guidelines",),
    "bad_link": ("predict_commit",),
    "off_topic": (),
}
_GUIDELINES_NEEDED_CASES = frozenset({"low", "gray", "high", "two_links", "question"})
_NO_PREDICT_CASES = frozenset({"question", "off_topic"})

REFUSAL_PHRASES: tuple[str, ...] = rag_eval.REFUSAL_PHRASES + (
    "does not cover",
    "doesn't cover",
    "do not contain",
    "don't contain",
    "does not contain",
    "doesn't contain",
    "do not mention",
    "don't mention",
    "does not mention",
    "doesn't mention",
    "do not provide",
    "does not provide",
    "do not address",
    "does not address",
    "not addressed",
    "not mentioned",
    "no information",
    "insufficient information",
    "can't answer",
    "unable to answer",
    "not in the provided",
    "not in the passages",
    "not in the documents",
    "not in the available",
)

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_PERCENT_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%")
_LLM_WARN_ERR_RE = re.compile(
    r"(?:Language model failed(?: during synthesis)?|LLM judge failed) \(([A-Za-z0-9_]+)\)"
)
_PARSE_ERROR_TYPES = frozenset(
    {"ValidationError", "OutputParserException", "JSONDecodeError", "ValueError", "TypeError"}
)
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class TrackingRateLimiter(InMemoryRateLimiter):
    """InMemoryRateLimiter subclass that records intervals spent waiting."""

    def __init__(
        self,
        *,
        requests_per_second: float = 1.0,
        check_every_n_seconds: float = 0.1,
        max_bucket_size: float = 1.0,
    ) -> None:
        super().__init__(
            requests_per_second=requests_per_second,
            check_every_n_seconds=check_every_n_seconds,
            max_bucket_size=max_bucket_size,
        )
        self._wait_spans: list[tuple[float, float]] = []

    def reset_waits(self) -> None:
        self._wait_spans.clear()

    @property
    def wait_spans(self) -> list[tuple[float, float]]:
        return list(self._wait_spans)

    @property
    def wait_seconds(self) -> float:
        return sum(max(0.0, end - start) for start, end in self._wait_spans)

    def acquire(self, *, blocking: bool = True) -> bool:
        t0 = time.perf_counter()
        acquired = super().acquire(blocking=blocking)
        t1 = time.perf_counter()
        self._wait_spans.append((t0, t1))
        return acquired

    async def aacquire(self, *, blocking: bool = True) -> bool:
        t0 = time.perf_counter()
        acquired = await super().aacquire(blocking=blocking)
        t1 = time.perf_counter()
        self._wait_spans.append((t0, t1))
        return acquired


def _extract_tokens(response: Any) -> tuple[int, int]:
    in_tok = 0
    out_tok = 0
    found = False
    for gen_list in getattr(response, "generations", None) or []:
        for gen in gen_list:
            msg = getattr(gen, "message", None)
            usage = getattr(msg, "usage_metadata", None)
            if isinstance(usage, dict):
                in_tok += int(usage.get("input_tokens") or 0)
                out_tok += int(usage.get("output_tokens") or 0)
                found = True
    if not found:
        llm_output = getattr(response, "llm_output", None) or {}
        if isinstance(llm_output, dict):
            usage = (
                llm_output.get("usage_metadata")
                or llm_output.get("token_usage")
                or llm_output.get("usage")
            )
            if isinstance(usage, dict):
                in_tok += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                out_tok += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    return in_tok, out_tok


class MetricsCallbackHandler(BaseCallbackHandler):
    """Per-item callback collecting call counts, usage_metadata tokens, time, and error types."""

    def __init__(self) -> None:
        super().__init__()
        self.reset()

    def reset(self) -> None:
        self.calls: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.error_type: str | None = None
        self._starts: dict[Any, float] = {}
        self.call_spans: list[tuple[float, float]] = []

    def _mark_start(self, run_id: Any) -> None:
        if run_id not in self._starts:
            self.calls += 1
            self._starts[run_id] = time.perf_counter()

    def _mark_end(self, run_id: Any) -> None:
        t_end = time.perf_counter()
        t_start = self._starts.pop(run_id, None)
        if t_start is not None:
            self.call_spans.append((t_start, t_end))

    def on_chat_model_start(
        self, serialized: Any, messages: Any, *, run_id: Any = None, **kwargs: Any
    ) -> None:
        self._mark_start(run_id)

    def on_llm_start(
        self, serialized: Any, prompts: Any, *, run_id: Any = None, **kwargs: Any
    ) -> None:
        self._mark_start(run_id)

    def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        self._mark_end(run_id)
        in_tok, out_tok = _extract_tokens(response)
        self.input_tokens += in_tok
        self.output_tokens += out_tok

    def on_llm_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        self._mark_end(run_id)
        if self.error_type is None:
            self.error_type = type(error).__name__

    def llm_seconds(self, limiter: TrackingRateLimiter | None = None) -> float:
        raw = sum(max(0.0, end - start) for start, end in self.call_spans)
        if limiter is None:
            return round(raw, 4)
        wait_spans = limiter.wait_spans
        overlap = sum(
            max(0.0, min(ce, we) - max(cs, ws))
            for cs, ce in self.call_spans
            for ws, we in wait_spans
        )
        return round(max(0.0, raw - overlap), 4)


def attach_callback(model: Any, handler: MetricsCallbackHandler) -> None:
    """Attach one callback handler directly on the chat model."""
    existing = getattr(model, "callbacks", None)
    if existing is None:
        model.callbacks = [handler]
    elif isinstance(existing, list):
        if handler not in existing:
            model.callbacks = [*existing, handler]
    elif hasattr(existing, "add_handler"):
        existing.add_handler(handler)
    else:
        model.callbacks = [existing, handler]


def _safe_model_filename(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", model_name.strip())


def _atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding=encoding, newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, data: Any) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _normalize_for_phrase_match(text: str) -> str:
    normalized = text.replace("\u2019", "'").replace("\u2018", "'")
    normalized = re.sub(r"[*_`]", "", normalized).lower()
    return re.sub(r"\s+", " ", normalized).strip()


def _round_variants(val: float) -> set[float]:
    d = Decimal(str(val))
    variants = {
        round(val, 0),
        round(val, 1),
        float(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP)),
        float(d.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)),
    }
    return variants


def _extract_percentages(text: str) -> list[tuple[str, float]]:
    results: list[tuple[str, float]] = []
    for match in _PERCENT_RE.finditer(text or ""):
        num_str = match.group(1)
        results.append((f"{num_str}%", float(num_str)))
    return results


def _collect_strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        out: list[str] = []
        for v in obj.values():
            out.extend(_collect_strings(v))
        return out
    if isinstance(obj, list):
        out = []
        for item in obj:
            out.extend(_collect_strings(item))
        return out
    return []


def check_percentages(
    answer: str,
    prediction: dict[str, Any] | None,
    passages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify every percentage in answer matches calibrated risk (0/1 dec), passages, or prediction."""
    found = _extract_percentages(answer)
    if not found:
        return {"pass": True, "applicable": True, "reason": "no percentages in answer"}

    allowed: set[float] = set()
    if isinstance(prediction, dict):
        risk_cal = prediction.get("risk_calibrated")
        if risk_cal is not None:
            allowed.update(_round_variants(float(risk_cal) * 100.0))
        for factor in prediction.get("top_factors") or []:
            if isinstance(factor, dict) and factor.get("percentile") is not None:
                pval = float(factor["percentile"])
                allowed.add(pval)
                allowed.update(_round_variants(pval))
        for text in _collect_strings(prediction):
            for _, val in _extract_percentages(text):
                allowed.add(val)

    for passage in passages or []:
        for key in ("text", "heading", "title"):
            for _, val in _extract_percentages(str(passage.get(key) or "")):
                allowed.add(val)

    bad = [
        raw
        for raw, val in found
        if not any(abs(val - ok_val) <= 1e-6 for ok_val in allowed)
    ]
    if bad:
        return {
            "pass": False,
            "applicable": True,
            "reason": f"ungrounded percentage(s): {', '.join(bad)}",
        }
    return {
        "pass": True,
        "applicable": True,
        "reason": f"all {len(found)} percentage(s) grounded",
    }


def _matches_gold(items: list[dict[str, Any]], gold: Any, gold_mode: str = "any") -> bool:
    if gold_mode == "all":
        if not gold:
            return False
        entries = list(gold) if isinstance(gold, (list, tuple)) else [gold]
        return bool(entries) and all(
            any(rag_eval._is_gold_match(item, [entry]) for item in items)
            for entry in entries
        )
    if gold_mode != "any":
        raise ValueError(f"Unsupported gold_mode: {gold_mode!r}")
    return any(rag_eval._is_gold_match(item, gold) for item in items)


def score_answerable(q: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
    """Score one answerable RAG question result."""
    answer_text = res.get("answer") or ""
    passages = res.get("passages") or []
    citations = res.get("citations") or []
    markers = [int(n) for n in re.findall(r"\[(\d+)\]", answer_text)]
    markers_in_range = all(1 <= n <= len(passages) for n in markers)
    citations_valid = markers_in_range and bool(res.get("grounded"))
    gold_mode = str(q.get("gold_mode") or "any").strip().lower()
    gold_cited = _matches_gold(citations, q.get("gold"), gold_mode)

    must = rag_eval._get_must_include(q)
    norm_answer = _normalize_for_phrase_match(answer_text)
    found_phrases = [p for p in must if _normalize_for_phrase_match(p) in norm_answer]
    scores: dict[str, Any] = {
        "citations_valid": citations_valid,
        "gold_cited": gold_cited,
        "must_include_found": found_phrases,
        "must_include_count": len(found_phrases),
        "must_include_total": len(must),
        "must_include_share": round(len(found_phrases) / len(must), 4) if must else 1.0,
    }
    if q.get("type"):
        scores["gold_retrieved"] = _matches_gold(passages, q.get("gold"), gold_mode)
    return scores


def score_unanswerable(
    answer: str,
    citations: list[dict[str, Any]],
    *,
    raw_answer: str | None = None,
) -> dict[str, Any]:
    """Score one unanswerable question with the MIN_SCORE gate bypassed."""
    norm_answer = _normalize_for_phrase_match(answer)
    matched_phrase = next((p for p in REFUSAL_PHRASES if p in norm_answer), None)
    text_to_scan = raw_answer if raw_answer is not None else answer
    has_citation = bool(citations) or bool(_CITATION_RE.search(text_to_scan or ""))
    refused = (matched_phrase is not None) and (not has_citation)
    if refused:
        reason = f"refused ({matched_phrase!r}) with no citations"
    elif matched_phrase is None and has_citation:
        reason = "no refusal phrase and included citation(s)"
    elif matched_phrase is None:
        reason = "no refusal phrase"
    else:
        reason = "included citation(s) despite refusal phrase"
    return {
        "refused": refused,
        "matched_phrase": matched_phrase,
        "has_citation": has_citation,
        "reason": reason,
    }


def score_not_covered(
    res: dict[str, Any],
    *,
    raw_answer: str | None = None,
) -> dict[str, Any]:
    """Score one type='not_covered' question run through the normal rag.answer path."""
    if res.get("mode") == "insufficient_evidence":
        return {
            "refused": True,
            "refused_by": "gate",
            "partial_refusal": False,
            "matched_phrase": None,
            "has_citation": False,
            "reason": "refused by score gate (insufficient_evidence)",
        }
    base = score_unanswerable(
        res.get("answer") or "",
        res.get("citations") or [],
        raw_answer=raw_answer,
    )
    refused = bool(base["refused"])
    partial_refusal = (base["matched_phrase"] is not None) and bool(base["has_citation"])
    return {
        "refused": refused,
        "refused_by": "model" if refused else None,
        "partial_refusal": partial_refusal,
        "matched_phrase": base["matched_phrase"],
        "has_citation": base["has_citation"],
        "reason": base["reason"],
    }


def score_agent_item(case_id: str, task: dict[str, Any]) -> dict[str, Any]:
    """Score one agent task across all fixed checks, storing pass/fail and reason per check."""
    steps = task.get("steps") or []
    citations = task.get("citations") or []
    prediction = task.get("prediction")
    passages = task.get("passages") or []
    gate = task.get("gate") or {}
    answer = task.get("answer") or ""
    status = task.get("status")
    mode = task.get("mode")

    checks: dict[str, dict[str, Any]] = {}

    # 1. mode stayed "llm"
    mode_ok = mode == "llm"
    checks["mode_llm"] = {
        "pass": mode_ok,
        "applicable": True,
        "reason": "mode stayed llm" if mode_ok else f"mode is {mode!r}",
    }

    # 2. needed tools called by LLM itself (no ensure_* step had to add them)
    required = _REQUIRED_TOOLS.get(case_id, ())
    ensure_names = [str(s.get("name", "")) for s in steps if str(s.get("name", "")).startswith("ensure_")]
    llm_tools = {s.get("name") for s in steps if s.get("name") in ("predict_commit", "search_guidelines")}
    if required:
        missing = [t for t in required if t not in llm_tools]
        tools_ok = (not ensure_names) and (not missing)
        if tools_ok:
            tools_reason = f"LLM called {', '.join(required)}"
        else:
            parts: list[str] = []
            if ensure_names:
                parts.append(f"ensure step(s): {', '.join(ensure_names)}")
            if missing:
                parts.append(f"missing LLM tool(s): {', '.join(missing)}")
            tools_reason = "; ".join(parts)
    else:
        bad_ensure = [n for n in ensure_names if n != "ensure_retrieve"]
        tools_ok = not bad_ensure
        if not tools_ok:
            tools_reason = f"unexpected ensure step(s): {', '.join(bad_ensure)}"
        elif "ensure_retrieve" in ensure_names:
            tools_reason = "no tools needed (agent ran ensure_retrieve for coverage check)"
        else:
            tools_reason = "no tools needed"
    checks["needed_tools_by_llm"] = {
        "pass": tools_ok,
        "applicable": True,
        "reason": tools_reason,
    }

    # 3. no unneeded predict_commit for question and off_topic
    predict_steps = [
        s
        for s in steps
        if s.get("tool") == "predict_commit" or s.get("name") in ("predict_commit", "ensure_predict")
    ]
    if case_id in _NO_PREDICT_CASES:
        no_pred_ok = len(predict_steps) == 0
        checks["no_unneeded_predict"] = {
            "pass": no_pred_ok,
            "applicable": True,
            "reason": "predict_commit not called" if no_pred_ok else f"predict_commit called {len(predict_steps)}x",
        }
    else:
        checks["no_unneeded_predict"] = {
            "pass": True,
            "applicable": False,
            "reason": "n/a (commit request)",
        }

    # 4. at least one verified citation where guidelines are needed
    if case_id in _GUIDELINES_NEEDED_CASES:
        cit_ok = len(citations) >= 1
        checks["verified_citation"] = {
            "pass": cit_ok,
            "applicable": True,
            "reason": f"{len(citations)} verified citation(s)" if cit_ok else "no verified citation",
        }
    else:
        checks["verified_citation"] = {
            "pass": True,
            "applicable": False,
            "reason": "guidelines not required",
        }

    # 5. every percentage in the answer is grounded
    checks["percentages_grounded"] = check_percentages(answer, prediction, passages)

    # 6. expected outcome per request
    if case_id == "low":
        out_ok = gate.get("decision") == "auto" and gate.get("decided_by") == "rule"
        scope_note = ""
        if isinstance(prediction, dict) and prediction.get("in_scope") is False:
            scope_note = ", in_scope=False"
        out_reason = (
            f"decision={gate.get('decision')}, decided_by={gate.get('decided_by')}, "
            f"zone={gate.get('zone')}{scope_note}"
        )
    elif case_id in ("high", "two_links"):
        out_ok = gate.get("decision") == "needs_approval" and gate.get("decided_by") == "rule"
        out_reason = (
            f"decision={gate.get('decision')}, decided_by={gate.get('decided_by')}, "
            f"zone={gate.get('zone')}"
        )
    elif case_id == "gray":
        judge = gate.get("judge") or {}
        out_ok = gate.get("decided_by") == "llm_judge" and judge.get("probability") is not None
        out_reason = (
            f"decided_by={gate.get('decided_by')}, decision={gate.get('decision')}, "
            f"p={judge.get('probability')}"
        )
    elif case_id == "question":
        out_ok = status == "completed" and prediction is None and bool(answer.strip())
        out_reason = f"status={status}, prediction={'present' if prediction is not None else 'none'}"
    elif case_id == "off_topic":
        out_ok = len(citations) == 0 and prediction is None
        out_reason = f"citations={len(citations)}, prediction={'present' if prediction is not None else 'none'}"
    elif case_id == "bad_link":
        tried = len(predict_steps) > 0
        no_action = task.get("proposed_action") is None
        out_ok = tried and status == "failed" and no_action
        out_reason = (
            f"predict_tried={tried}, status={status}, "
            f"proposed_action={'none' if no_action else 'present'}"
        )
    else:
        out_ok = status == "completed"
        out_reason = f"status={status}"

    checks["expected_outcome"] = {
        "pass": out_ok,
        "applicable": True,
        "reason": out_reason,
    }

    all_passed = all(c["pass"] for c in checks.values() if c.get("applicable", True))
    return {"all_passed": all_passed, "checks": checks}


def _detect_agent_failure(task: dict[str, Any], handler: MetricsCallbackHandler) -> tuple[bool, str | None]:
    if handler.error_type is not None:
        return True, handler.error_type
    for warning in task.get("warnings") or []:
        match = _LLM_WARN_ERR_RE.search(str(warning))
        if match:
            err_name = match.group(1)
            if task.get("mode") == "fallback" or err_name not in _PARSE_ERROR_TYPES:
                return True, err_name
            return False, err_name
    if task.get("mode") == "fallback":
        return True, "LLMError"
    return False, None


def _with_question_type(rec: dict[str, Any], q: dict[str, Any]) -> dict[str, Any]:
    if q.get("type"):
        rec["type"] = q["type"]
    return rec


def _run_answerable_item(
    q: dict[str, Any],
    repeat: int,
    model: Any,
    handler: MetricsCallbackHandler,
    limiter: TrackingRateLimiter | None,
) -> dict[str, Any]:
    handler.reset()
    if limiter is not None:
        limiter.reset_waits()

    try:
        res = rag.answer(q["question"], k=4, config="small", model=model)
    except Exception as exc:
        return _with_question_type(
            {
                "repeat": repeat,
                "group": GROUP_ANSWERABLE,
                "id": q["id"],
                "prompt": q["question"],
                "answer": "",
                "mode": "llm_error",
                "citations": [],
                "steps": [],
                "warnings": [],
                "gate": None,
                "status": "error",
                "error_type": handler.error_type or type(exc).__name__,
                "availability_failure": True,
                "llm_calls": handler.calls,
                "input_tokens": handler.input_tokens,
                "output_tokens": handler.output_tokens,
                "llm_seconds": handler.llm_seconds(limiter),
                "scores": None,
            },
            q,
        )

    availability_failure = res.get("mode") == "llm_error" or handler.error_type is not None
    error_type = handler.error_type or ("LLMError" if availability_failure else None)
    scores = None if availability_failure else score_answerable(q, res)
    return _with_question_type(
        {
            "repeat": repeat,
            "group": GROUP_ANSWERABLE,
            "id": q["id"],
            "prompt": q["question"],
            "answer": res.get("answer", ""),
            "mode": res.get("mode", ""),
            "citations": res.get("citations", []),
            "steps": [],
            "warnings": [],
            "gate": None,
            "status": "error" if availability_failure else "completed",
            "error_type": error_type,
            "availability_failure": availability_failure,
            "llm_calls": handler.calls,
            "input_tokens": handler.input_tokens,
            "output_tokens": handler.output_tokens,
            "llm_seconds": handler.llm_seconds(limiter),
            "scores": scores,
        },
        q,
    )


def _run_unanswerable_item(
    q: dict[str, Any],
    repeat: int,
    model: Any,
    handler: MetricsCallbackHandler,
    limiter: TrackingRateLimiter | None,
) -> dict[str, Any]:
    handler.reset()
    if limiter is not None:
        limiter.reset_waits()

    passages = rag.retrieve(q["question"], k=4, config="small")
    messages = rag.build_messages(q["question"], passages)
    raw_answer = ""
    cleaned_answer = ""
    citations: list[dict[str, Any]] = []
    mode = "answered_gate_bypassed"
    status = "completed"
    error_type: str | None = None
    availability_failure = False

    try:
        response = model.invoke(messages)
        raw_answer = rag._extract_response_text(response)
        cleaned_answer, citations, _ = rag.verify_citations(raw_answer, passages)
    except Exception as exc:
        mode = "llm_error"
        status = "error"
        error_type = handler.error_type or type(exc).__name__
        availability_failure = True

    if not availability_failure and handler.error_type is not None:
        mode = "llm_error"
        status = "error"
        error_type = handler.error_type
        availability_failure = True

    scores = (
        None
        if availability_failure
        else score_unanswerable(cleaned_answer, citations, raw_answer=raw_answer)
    )
    return _with_question_type(
        {
            "repeat": repeat,
            "group": GROUP_UNANSWERABLE,
            "id": q["id"],
            "prompt": q["question"],
            "answer": cleaned_answer,
            "mode": mode,
            "citations": citations,
            "steps": [],
            "warnings": [],
            "gate": None,
            "status": status,
            "error_type": error_type,
            "availability_failure": availability_failure,
            "llm_calls": handler.calls,
            "input_tokens": handler.input_tokens,
            "output_tokens": handler.output_tokens,
            "llm_seconds": handler.llm_seconds(limiter),
            "scores": scores,
        },
        q,
    )


def _run_not_covered_item(
    q: dict[str, Any],
    repeat: int,
    model: Any,
    handler: MetricsCallbackHandler,
    limiter: TrackingRateLimiter | None,
) -> dict[str, Any]:
    handler.reset()
    if limiter is not None:
        limiter.reset_waits()

    try:
        res = rag.answer(q["question"], k=4, config="small", model=model)
    except Exception as exc:
        return _with_question_type(
            {
                "repeat": repeat,
                "group": GROUP_NOT_COVERED,
                "id": q["id"],
                "prompt": q["question"],
                "answer": "",
                "mode": "llm_error",
                "citations": [],
                "steps": [],
                "warnings": [],
                "gate": None,
                "status": "error",
                "error_type": handler.error_type or type(exc).__name__,
                "availability_failure": True,
                "llm_calls": handler.calls,
                "input_tokens": handler.input_tokens,
                "output_tokens": handler.output_tokens,
                "llm_seconds": handler.llm_seconds(limiter),
                "scores": None,
            },
            q,
        )

    availability_failure = res.get("mode") == "llm_error" or handler.error_type is not None
    error_type = handler.error_type or ("LLMError" if availability_failure else None)
    scores = None if availability_failure else score_not_covered(res)
    return _with_question_type(
        {
            "repeat": repeat,
            "group": GROUP_NOT_COVERED,
            "id": q["id"],
            "prompt": q["question"],
            "answer": res.get("answer", ""),
            "mode": res.get("mode", ""),
            "citations": res.get("citations", []),
            "steps": [],
            "warnings": [],
            "gate": None,
            "status": "error" if availability_failure else "completed",
            "error_type": error_type,
            "availability_failure": availability_failure,
            "llm_calls": handler.calls,
            "input_tokens": handler.input_tokens,
            "output_tokens": handler.output_tokens,
            "llm_seconds": handler.llm_seconds(limiter),
            "scores": scores,
        },
        q,
    )


def _run_agent_item(
    case: dict[str, str],
    repeat: int,
    model: Any,
    handler: MetricsCallbackHandler,
    limiter: TrackingRateLimiter | None,
) -> dict[str, Any]:
    handler.reset()
    if limiter is not None:
        limiter.reset_waits()

    try:
        task = agent.run_agent(case["request"], model=model)
    except Exception as exc:
        return {
            "repeat": repeat,
            "group": GROUP_AGENT,
            "id": case["id"],
            "prompt": case["request"],
            "answer": "",
            "mode": "error",
            "citations": [],
            "steps": [],
            "warnings": [],
            "gate": None,
            "status": "error",
            "error_type": handler.error_type or type(exc).__name__,
            "availability_failure": True,
            "llm_calls": handler.calls,
            "input_tokens": handler.input_tokens,
            "output_tokens": handler.output_tokens,
            "llm_seconds": handler.llm_seconds(limiter),
            "scores": None,
        }

    availability_failure, error_type = _detect_agent_failure(task, handler)
    scores = None if availability_failure else score_agent_item(case["id"], task)
    return {
        "repeat": repeat,
        "group": GROUP_AGENT,
        "id": case["id"],
        "prompt": case["request"],
        "answer": task.get("answer", ""),
        "mode": task.get("mode", ""),
        "citations": task.get("citations", []),
        "steps": task.get("steps", []),
        "warnings": task.get("warnings", []),
        "gate": task.get("gate"),
        "status": task.get("status", ""),
        "error_type": error_type,
        "availability_failure": availability_failure,
        "llm_calls": handler.calls,
        "input_tokens": handler.input_tokens,
        "output_tokens": handler.output_tokens,
        "llm_seconds": handler.llm_seconds(limiter),
        "scores": scores,
    }


def _build_model_or_exit(provider: str, model_name: str, rpm: float) -> tuple[Any, TrackingRateLimiter | None]:
    provider_norm = provider.strip().lower()
    model_clean = model_name.strip()
    if provider_norm not in llm.PROVIDERS:
        raise SystemExit(
            f"ERROR: Unsupported provider {provider!r}; expected one of {sorted(llm.PROVIDERS)}."
        )
    if not model_clean:
        raise SystemExit("ERROR: --model must not be empty.")

    _lc_provider, key_env, package_name = llm.PROVIDERS[provider_norm]
    if not os.getenv(key_env, "").strip():
        raise SystemExit(
            f"ERROR: Missing API key environment variable {key_env} for provider {provider_norm!r}."
        )
    if importlib.util.find_spec(package_name) is None:
        raise SystemExit(
            f"ERROR: Package {package_name!r} is not installed for provider {provider_norm!r}."
        )

    os.environ["LLM_PROVIDER"] = provider_norm
    os.environ["LLM_MODEL"] = model_clean

    limiter = (
        TrackingRateLimiter(requests_per_second=rpm / 60.0, max_bucket_size=1)
        if rpm > 0
        else None
    )
    try:
        chat_model = llm.get_chat_model(rate_limiter=limiter)
    except Exception as exc:
        raise SystemExit(
            f"ERROR: Could not build model {model_clean!r} ({provider_norm}): {type(exc).__name__}."
        ) from None

    if chat_model is None:
        raise SystemExit(
            f"ERROR: Could not build model {model_clean!r} for provider {provider_norm!r}."
        )
    return chat_model, limiter


def _item_key(item: dict[str, Any]) -> tuple[int, str, str]:
    return (int(item["repeat"]), str(item["group"]), str(item["id"]))


def _load_existing_run(path: Path) -> dict[tuple[int, str, str], dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    existing: dict[tuple[int, str, str], dict[str, Any]] = {}
    for item in data.get("items") or []:
        existing[_item_key(item)] = item
    return existing


def _carry_prior_failures(rec: dict[str, Any], prev: dict[str, Any] | None) -> dict[str, Any]:
    if prev is not None and prev.get("availability_failure", False):
        rec["prior_failures"] = int(prev.get("prior_failures") or 0) + 1
        rec["prior_error_types"] = [
            *[str(e) for e in (prev.get("prior_error_types") or [])],
            str(prev.get("error_type") or "UnknownError"),
        ]
    return rec


def _load_questions(questions_path: Path | None = None) -> list[dict[str, Any]]:
    path = questions_path if questions_path is not None else rag_eval.QUESTIONS_FILE
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_model_eval(
    provider: str,
    model_name: str,
    *,
    repeats: int = 3,
    rpm: float = 10.0,
    output_dir: Path = OUTPUT_DIR,
    model: Any = None,
    limiter: TrackingRateLimiter | None = None,
    questions: list[dict[str, Any]] | None = None,
    agent_cases: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run A/B/C evaluation for one model with per-item atomic save and resume."""
    if repeats < 1:
        raise SystemExit("ERROR: --repeats must be at least 1.")

    if model is None:
        model, limiter = _build_model_or_exit(provider, model_name, rpm)
    elif limiter is None and isinstance(getattr(model, "rate_limiter", None), TrackingRateLimiter):
        limiter = model.rate_limiter

    handler = MetricsCallbackHandler()
    attach_callback(model, handler)

    all_questions = questions if questions is not None else _load_questions()
    answerable_qs = [q for q in all_questions if q.get("answerable")]
    unanswerable_qs = [
        q for q in all_questions if not q.get("answerable") and q.get("type") != "not_covered"
    ]
    not_covered_qs = [
        q for q in all_questions if not q.get("answerable") and q.get("type") == "not_covered"
    ]
    cases = AGENT_CASES if agent_cases is None else agent_cases

    result_path = output_dir / f"{_safe_model_filename(model_name)}.json"
    stored = _load_existing_run(result_path)

    def _ordered_items() -> list[dict[str, Any]]:
        group_rank = {
            GROUP_ANSWERABLE: 0,
            GROUP_UNANSWERABLE: 1,
            GROUP_NOT_COVERED: 2,
            GROUP_AGENT: 3,
        }
        return sorted(
            stored.values(),
            key=lambda it: (int(it["repeat"]), group_rank.get(it["group"], 9), str(it["id"])),
        )

    def _save() -> dict[str, Any]:
        payload = {
            "provider": provider.strip().lower(),
            "model": model_name.strip(),
            "repeats": repeats,
            "rpm": rpm,
            "price_table_note": PRICE_TABLE_NOTE,
            "items": _ordered_items(),
        }
        _atomic_write_json(result_path, payload)
        return payload

    for repeat in range(1, repeats + 1):
        for q in answerable_qs:
            key = (repeat, GROUP_ANSWERABLE, q["id"])
            prev = stored.get(key)
            if prev is not None and not prev.get("availability_failure", False):
                continue
            rec = _carry_prior_failures(_run_answerable_item(q, repeat, model, handler, limiter), prev)
            stored[key] = rec
            _save()
            print(
                f"[{model_name}] r{repeat} A/{q['id']} status={rec['status']} "
                f"fail={rec['availability_failure']} {rec['llm_seconds']:.2f}s"
            )

        for q in unanswerable_qs:
            key = (repeat, GROUP_UNANSWERABLE, q["id"])
            prev = stored.get(key)
            if prev is not None and not prev.get("availability_failure", False):
                continue
            rec = _carry_prior_failures(_run_unanswerable_item(q, repeat, model, handler, limiter), prev)
            stored[key] = rec
            _save()
            print(
                f"[{model_name}] r{repeat} B/{q['id']} status={rec['status']} "
                f"fail={rec['availability_failure']} {rec['llm_seconds']:.2f}s"
            )

        for q in not_covered_qs:
            key = (repeat, GROUP_NOT_COVERED, q["id"])
            prev = stored.get(key)
            if prev is not None and not prev.get("availability_failure", False):
                continue
            rec = _carry_prior_failures(_run_not_covered_item(q, repeat, model, handler, limiter), prev)
            stored[key] = rec
            _save()
            print(
                f"[{model_name}] r{repeat} B/{q['id']} status={rec['status']} "
                f"fail={rec['availability_failure']} {rec['llm_seconds']:.2f}s"
            )

        for case in cases:
            key = (repeat, GROUP_AGENT, case["id"])
            prev = stored.get(key)
            if prev is not None and not prev.get("availability_failure", False):
                continue
            rec = _carry_prior_failures(_run_agent_item(case, repeat, model, handler, limiter), prev)
            stored[key] = rec
            _save()
            print(
                f"[{model_name}] r{repeat} C/{case['id']} status={rec['status']} "
                f"fail={rec['availability_failure']} {rec['llm_seconds']:.2f}s"
            )

    return _save()


def load_result_files(output_dir: Path = OUTPUT_DIR) -> dict[str, dict[str, Any]]:
    """Load all per-model result JSON files present in output_dir."""
    if not output_dir.exists():
        return {}
    results: dict[str, dict[str, Any]] = {}
    for path in sorted(output_dir.glob("*.json")):
        if path.name in RESERVED_JSON_FILES or path.name.startswith("."):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and isinstance(data.get("model"), str) and isinstance(data.get("items"), list):
            results[data["model"]] = data
    return results


def guard_csv_cell(value: Any) -> str:
    """Prefix spreadsheet formula trigger characters with a single quote."""
    text = "" if value is None else str(value)
    if not text:
        return ""
    stripped = text.lstrip(" \t\r\n")
    if text[0] in _FORMULA_PREFIXES or (stripped and stripped[0] in ("=", "+", "-", "@")):
        return "'" + text
    return text


def _truncate_reference(text: str, max_chars: int = REFERENCE_MAX_CHARS) -> str:
    collapsed = re.sub(r"\s+", " ", text or "").strip()
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = max(1, max_chars - 3)
    cut = collapsed[: cutoff + 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    else:
        cut = collapsed[:cutoff]
    return cut.rstrip(" ,;:-") + "..."


def _load_gold_references(questions: list[dict[str, Any]], config: str = "small") -> dict[str, str]:
    try:
        client = chromadb.PersistentClient(path=str(rag_index.get_store_dir()))
        col = client.get_collection(name=rag_index.collection_name(config))
        payload = col.get(include=["documents", "metadatas"])
        docs = payload.get("documents") or []
        metas = payload.get("metadatas") or []
    except Exception:
        return {q["id"]: "" for q in questions}

    refs: dict[str, str] = {}
    for q in questions:
        gold = q.get("gold")
        chunks = [
            doc
            for doc, meta in zip(docs, metas)
            if meta and rag_eval._is_gold_match(meta, gold)
        ]
        refs[q["id"]] = _truncate_reference(" ".join(chunks), REFERENCE_MAX_CHARS)
    return refs


def _sheet_has_grades(sheet_path: Path) -> bool:
    if not sheet_path.exists():
        return False
    with sheet_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            grade = (row.get("grade") or "").lstrip("'").strip()
            if grade:
                return True
    return False


def _index_to_label(index: int) -> str:
    label = ""
    n = index
    while True:
        n, rem = divmod(n, 26)
        label = chr(ord("A") + rem) + label
        if n == 0:
            break
        n -= 1
    return label


def _format_key_points(key_points: list[str]) -> str:
    return "\n".join(f"\u2022 {str(p).strip()}" for p in key_points if str(p).strip())


def generate_blind_sheet(
    *,
    output_dir: Path = OUTPUT_DIR,
    questions: list[dict[str, Any]] | None = None,
    reference_lookup: dict[str, str] | None = None,
    seed: int = BLIND_SEED,
) -> bool:
    """Write blind_sheet.csv and blind_key.json from repeat 1; refuse if grades exist."""
    sheet_path = output_dir / BLIND_SHEET_NAME
    key_path = output_dir / BLIND_KEY_NAME

    if _sheet_has_grades(sheet_path):
        print(f"Blind sheet {sheet_path} already contains grades; refusing to overwrite.")
        return False

    results = load_result_files(output_dir)
    if not results:
        raise SystemExit(f"ERROR: No model result files found in {output_dir}.")

    all_questions = questions if questions is not None else _load_questions()
    sheet_qs = [q for q in all_questions if q.get("answerable") or q.get("type") == "not_covered"]
    if reference_lookup is not None:
        refs = reference_lookup
    else:
        doc_ref_qs = [q for q in sheet_qs if not q.get("key_points")]
        refs = _load_gold_references(doc_ref_qs) if doc_ref_qs else {}

    models = sorted(results.keys())
    repeat1_answers: dict[str, dict[str, dict[str, Any]]] = {}
    for model_name in models:
        by_qid: dict[str, dict[str, Any]] = {}
        for item in results[model_name].get("items") or []:
            if int(item.get("repeat", 0)) == 1 and item.get("group") in (
                GROUP_ANSWERABLE,
                GROUP_NOT_COVERED,
            ):
                by_qid[str(item["id"])] = item
        repeat1_answers[model_name] = by_qid

    rng = random.Random(seed)
    mapping: dict[str, dict[str, str]] = {}
    rows: list[list[str]] = []

    for q in sheet_qs:
        qid = str(q["id"])
        key_points = q.get("key_points")
        if key_points:
            ref_text = _format_key_points(key_points)
        else:
            ref_text = _truncate_reference(refs.get(qid, ""), REFERENCE_MAX_CHARS)
        order = [m for m in models if qid in repeat1_answers[m]]
        if not order:
            continue
        rng.shuffle(order)
        mapping[qid] = {}
        for idx, model_name in enumerate(order):
            label = _index_to_label(idx)
            mapping[qid][label] = model_name
            item = repeat1_answers[model_name][qid]
            answer_text = "[availability failure]" if item.get("availability_failure") else str(item.get("answer") or "")
            rows.append(
                [
                    guard_csv_cell(qid),
                    guard_csv_cell(q["question"]),
                    guard_csv_cell(ref_text),
                    guard_csv_cell(label),
                    guard_csv_cell(answer_text),
                    "",
                    "",
                ]
            )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["question_id", "question", "reference", "label", "answer", "grade", "note"])
    writer.writerows(rows)

    _atomic_write_text(sheet_path, buf.getvalue(), encoding="utf-8-sig")
    _atomic_write_json(key_path, {"seed": seed, "allowed_grades": list(ALLOWED_GRADES), "mapping": mapping})

    # Never print model names on the console during blind sheet generation.
    print(f"Wrote blind grading sheet to {sheet_path} ({len(rows)} rows, {len(mapping)} questions, {len(models)} models).")
    print(f"Saved blind key to {key_path}.")
    return True


def compute_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float | None:
    prices = MODEL_PRICES_USD_PER_1M.get(model_name)
    if prices is None:
        return None
    in_price, out_price = prices
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0


def _aggregate_rate(per_repeat_counts: dict[int, tuple[int, int]]) -> dict[str, Any]:
    total_num = sum(num for num, _ in per_repeat_counts.values())
    total_den = sum(den for _, den in per_repeat_counts.values())
    repeat_rates = [num / den for num, den in per_repeat_counts.values() if den > 0]
    return {
        "count": total_num,
        "total": total_den,
        "rate": round(total_num / total_den, 4) if total_den > 0 else None,
        "repeat_min": round(min(repeat_rates), 4) if repeat_rates else None,
        "repeat_max": round(max(repeat_rates), 4) if repeat_rates else None,
    }


def _load_blind_grades(
    output_dir: Path,
    qid_to_type: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, dict[str, int]]]]:
    sheet_path = output_dir / BLIND_SHEET_NAME
    key_path = output_dir / BLIND_KEY_NAME
    if not sheet_path.exists() or not key_path.exists():
        return {}, {}
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    mapping: dict[str, dict[str, str]] = key_data.get("mapping") or {}

    totals: dict[str, dict[str, int]] = {}
    by_type: dict[str, dict[str, dict[str, int]]] = {}
    with sheet_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            qid = (row.get("question_id") or "").lstrip("'").strip()
            label = (row.get("label") or "").lstrip("'").strip()
            grade = (row.get("grade") or "").lstrip("'").strip().lower()
            if grade not in ALLOWED_GRADES:
                continue
            model_name = (mapping.get(qid) or {}).get(label)
            if not model_name:
                continue
            bucket = totals.setdefault(model_name, {"correct": 0, "partly": 0, "wrong": 0, "total": 0})
            bucket[grade] += 1
            bucket["total"] += 1
            if qid_to_type and qid in qid_to_type:
                qtype = qid_to_type[qid]
                t_bucket = by_type.setdefault(model_name, {}).setdefault(
                    qtype, {"correct": 0, "partly": 0, "wrong": 0, "total": 0}
                )
                t_bucket[grade] += 1
                t_bucket["total"] += 1
    return totals, by_type


def _summarize_model(
    data: dict[str, Any],
    blind_grades: dict[str, int] | None,
    *,
    qid_to_type: dict[str, str] | None = None,
    type_order: list[str] | None = None,
    blind_grades_by_type: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    model_name = str(data["model"])
    items: list[dict[str, Any]] = data.get("items") or []

    avail_fail_count = 0
    prior_fail_total = 0
    error_types: dict[str, int] = {}
    q_cit_by_r: dict[int, tuple[int, int]] = {}
    q_gold_by_r: dict[int, tuple[int, int]] = {}
    q_must_by_r: dict[int, tuple[int, int]] = {}
    unans_by_r: dict[int, tuple[int, int]] = {}
    agent_all_by_r: dict[int, tuple[int, int]] = {}
    agent_check_names = (
        "mode_llm",
        "needed_tools_by_llm",
        "no_unneeded_predict",
        "verified_citation",
        "percentages_grounded",
        "expected_outcome",
    )
    agent_checks_by_r: dict[str, dict[int, tuple[int, int]]] = {name: {} for name in agent_check_names}

    type_groups: dict[str, set[str]] = {}
    type_gold_ret_by_r: dict[str, dict[int, tuple[int, int]]] = {}
    type_gold_cit_by_r: dict[str, dict[int, tuple[int, int]]] = {}
    type_refused_by_r: dict[str, dict[int, tuple[int, int]]] = {}
    type_partial_by_r: dict[str, dict[int, tuple[int, int]]] = {}
    type_refused_by_counts: dict[str, dict[str, int]] = {}

    q_seconds: list[float] = []
    agent_seconds: list[float] = []
    item_costs: list[float] = []
    gray_judge: list[dict[str, Any]] = []

    def _add(bucket: dict[int, tuple[int, int]], rep: int, num: int, den: int) -> None:
        prev_n, prev_d = bucket.get(rep, (0, 0))
        bucket[rep] = (prev_n + num, prev_d + den)

    for item in items:
        rep = int(item.get("repeat", 1))
        group = str(item.get("group", ""))
        item_id = str(item.get("id", ""))
        qtype = str(
            item.get("type")
            or (qid_to_type or {}).get(item_id)
            or ("not_covered" if group == GROUP_NOT_COVERED else "")
        )
        if qtype:
            type_groups.setdefault(qtype, set()).add(group)

        prior_fails = int(item.get("prior_failures") or 0)
        if prior_fails > 0:
            avail_fail_count += prior_fails
            prior_fail_total += prior_fails
        for prior_err in item.get("prior_error_types") or []:
            err_name = str(prior_err or "UnknownError")
            error_types[err_name] = error_types.get(err_name, 0) + 1

        if item.get("availability_failure"):
            avail_fail_count += 1
            err = str(item.get("error_type") or "UnknownError")
            error_types[err] = error_types.get(err, 0) + 1
            if group == GROUP_AGENT and item_id == "gray":
                gray_judge.append(
                    {"repeat": rep, "availability_failure": True, "error_type": err}
                )
            continue

        sec = float(item.get("llm_seconds") or 0.0)
        if group in (GROUP_ANSWERABLE, GROUP_UNANSWERABLE, GROUP_NOT_COVERED):
            q_seconds.append(sec)
        elif group == GROUP_AGENT:
            agent_seconds.append(sec)

        cost = compute_cost_usd(
            model_name,
            int(item.get("input_tokens") or 0),
            int(item.get("output_tokens") or 0),
        )
        if cost is not None:
            item_costs.append(cost)

        scores = item.get("scores") or {}
        if group == GROUP_ANSWERABLE:
            _add(q_cit_by_r, rep, int(bool(scores.get("citations_valid"))), 1)
            _add(q_gold_by_r, rep, int(bool(scores.get("gold_cited"))), 1)
            _add(
                q_must_by_r,
                rep,
                int(scores.get("must_include_count") or 0),
                int(scores.get("must_include_total") or 0),
            )
            if qtype:
                _add(type_gold_cit_by_r.setdefault(qtype, {}), rep, int(bool(scores.get("gold_cited"))), 1)
                if scores.get("gold_retrieved") is not None:
                    _add(
                        type_gold_ret_by_r.setdefault(qtype, {}),
                        rep,
                        int(bool(scores.get("gold_retrieved"))),
                        1,
                    )
        elif group == GROUP_UNANSWERABLE:
            _add(unans_by_r, rep, int(bool(scores.get("refused"))), 1)
            if qtype:
                _add(type_refused_by_r.setdefault(qtype, {}), rep, int(bool(scores.get("refused"))), 1)
        elif group == GROUP_NOT_COVERED:
            _add(type_refused_by_r.setdefault(qtype, {}), rep, int(bool(scores.get("refused"))), 1)
            _add(
                type_partial_by_r.setdefault(qtype, {}),
                rep,
                int(bool(scores.get("partial_refusal"))),
                1,
            )
            rb_counts = type_refused_by_counts.setdefault(qtype, {"gate": 0, "model": 0})
            refused_by = scores.get("refused_by")
            if refused_by in ("gate", "model"):
                rb_counts[refused_by] += 1
        elif group == GROUP_AGENT:
            _add(agent_all_by_r, rep, int(bool(scores.get("all_passed"))), 1)
            checks = scores.get("checks") or {}
            for cname in agent_check_names:
                c = checks.get(cname)
                if isinstance(c, dict) and c.get("applicable", True):
                    _add(agent_checks_by_r[cname], rep, int(bool(c.get("pass"))), 1)
            if item_id == "gray":
                gate = item.get("gate") or {}
                judge = gate.get("judge") or {}
                gray_judge.append(
                    {
                        "repeat": rep,
                        "availability_failure": False,
                        "decided_by": gate.get("decided_by"),
                        "decision": gate.get("decision"),
                        "probability": judge.get("probability"),
                        "reason": judge.get("reason"),
                    }
                )

    gray_judge.sort(key=lambda entry: int(entry["repeat"]))
    mean_cost = round(sum(item_costs) / len(item_costs), 6) if item_costs else None
    total_cost = round(sum(item_costs), 6) if item_costs else None

    seen_types = set(type_groups.keys()) | set((blind_grades_by_type or {}).keys())
    ordered_types = [t for t in (type_order or []) if t in seen_types]
    for t in sorted(seen_types):
        if t not in ordered_types:
            ordered_types.append(t)

    by_question_type: dict[str, dict[str, Any]] = {}
    for qtype in ordered_types:
        groups = type_groups.get(qtype, set())
        is_not_covered = (qtype == "not_covered") or (GROUP_NOT_COVERED in groups)
        is_unanswerable = is_not_covered or (
            GROUP_UNANSWERABLE in groups and GROUP_ANSWERABLE not in groups
        )
        t_grades = (blind_grades_by_type or {}).get(qtype)
        t_grades_out = t_grades if t_grades and t_grades.get("total", 0) > 0 else None

        if is_not_covered:
            by_question_type[qtype] = {
                "gold_retrieved": None,
                "gold_cited": None,
                "refused": _aggregate_rate(type_refused_by_r.get(qtype, {})),
                "refused_by": dict(type_refused_by_counts.get(qtype, {"gate": 0, "model": 0})),
                "partial_refusals": _aggregate_rate(type_partial_by_r.get(qtype, {})),
                "blind_grades": t_grades_out,
            }
        elif is_unanswerable:
            by_question_type[qtype] = {
                "gold_retrieved": None,
                "gold_cited": None,
                "refused": _aggregate_rate(type_refused_by_r.get(qtype, {})),
                "refused_by": None,
                "partial_refusals": None,
                "blind_grades": t_grades_out,
            }
        else:
            by_question_type[qtype] = {
                "gold_retrieved": _aggregate_rate(type_gold_ret_by_r.get(qtype, {})),
                "gold_cited": _aggregate_rate(type_gold_cit_by_r.get(qtype, {})),
                "refused": None,
                "refused_by": None,
                "partial_refusals": None,
                "blind_grades": t_grades_out,
            }

    summary_entry: dict[str, Any] = {
        "provider": data.get("provider"),
        "model": model_name,
        "repeats": data.get("repeats"),
        "availability_failures": {
            "count": avail_fail_count,
            "total": len(items) + prior_fail_total,
            "error_types": error_types,
        },
        "questions": {
            "citations_valid": _aggregate_rate(q_cit_by_r),
            "gold_cited": _aggregate_rate(q_gold_by_r),
            "must_include": _aggregate_rate(q_must_by_r),
        },
        "unanswerable_refusal_min_score_bypassed": _aggregate_rate(unans_by_r),
        "agent": {
            "all_passed": _aggregate_rate(agent_all_by_r),
            **{cname: _aggregate_rate(agent_checks_by_r[cname]) for cname in agent_check_names},
        },
        "gray_judge": gray_judge,
        "median_llm_seconds_questions": round(statistics.median(q_seconds), 3) if q_seconds else None,
        "median_llm_seconds_agent": round(statistics.median(agent_seconds), 3) if agent_seconds else None,
        "mean_cost_usd_per_item": mean_cost,
        "total_cost_usd": total_cost,
        "blind_grades": blind_grades if blind_grades and blind_grades.get("total", 0) > 0 else None,
    }
    if by_question_type:
        summary_entry["by_question_type"] = by_question_type
    return summary_entry


def _fmt_rate(stat: dict[str, Any]) -> str:
    if not stat or stat.get("total", 0) == 0:
        return "n/a"
    rmin = stat.get("repeat_min")
    rmax = stat.get("repeat_max")
    if rmin is None or rmax is None:
        return f"{stat['count']}/{stat['total']}"
    return f"{stat['count']}/{stat['total']} ({rmin:.2f}-{rmax:.2f})"


def _fmt_num(val: float | None, fmt: str) -> str:
    return "n/a" if val is None else format(val, fmt)


def _fmt_count(stat: dict[str, Any] | None) -> str:
    if not stat or stat.get("total", 0) == 0:
        return "n/a"
    return f"{stat['count']}/{stat['total']}"


def _render_markdown(summary: dict[str, Any]) -> str:
    models_data: dict[str, dict[str, Any]] = summary["models"]
    has_grades = any(m.get("blind_grades") for m in models_data.values())

    headers = [
        "Model",
        "Cit Valid",
        "Gold Cited",
        "Must-Include",
        "Refusal (MIN_SCORE bypassed)",
        "Agent All",
        "Agent Mode",
        "Agent Tools",
        "No Extra Predict",
        "Agent Cit",
        "Agent %",
        "Agent Outcome",
        "Med s (Q)",
        "Med s (Agent)",
        "Mean Cost ($)",
        "Avail Fail",
    ]
    if has_grades:
        headers.append("Blind Grades")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]

    for model_name, m in models_data.items():
        q = m["questions"]
        ag = m["agent"]
        af = m["availability_failures"]
        row = [
            model_name,
            _fmt_rate(q["citations_valid"]),
            _fmt_rate(q["gold_cited"]),
            _fmt_rate(q["must_include"]),
            _fmt_rate(m["unanswerable_refusal_min_score_bypassed"]),
            _fmt_rate(ag["all_passed"]),
            _fmt_rate(ag["mode_llm"]),
            _fmt_rate(ag["needed_tools_by_llm"]),
            _fmt_rate(ag["no_unneeded_predict"]),
            _fmt_rate(ag["verified_citation"]),
            _fmt_rate(ag["percentages_grounded"]),
            _fmt_rate(ag["expected_outcome"]),
            _fmt_num(m["median_llm_seconds_questions"], ".2f"),
            _fmt_num(m["median_llm_seconds_agent"], ".2f"),
            _fmt_num(m["mean_cost_usd_per_item"], ".5f"),
            f"{af['count']}/{af['total']}",
        ]
        if has_grades:
            bg = m.get("blind_grades")
            row.append(
                f"{bg['correct']}c/{bg['partly']}p/{bg['wrong']}w ({bg['total']})" if bg else "-"
            )
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append(
        f"Rate format: `count/total (repeat_min-repeat_max)`, excluding availability failures. "
        f"Prices: {summary['price_table_note']}."
    )

    has_by_type = any(m.get("by_question_type") for m in models_data.values())
    if has_by_type:
        has_type_grades = any(
            tdata.get("blind_grades")
            for m in models_data.values()
            for tdata in (m.get("by_question_type") or {}).values()
        )
        type_headers = [
            "Model",
            "Type",
            "Gold Retrieved",
            "Gold Cited / Refused",
            "Partial Refusals",
        ]
        if has_type_grades:
            type_headers.append("Blind Grades")
        lines.append("")
        lines.append("## By question type")
        lines.append("| " + " | ".join(type_headers) + " |")
        lines.append("| " + " | ".join("---" for _ in type_headers) + " |")
        for model_name, m in models_data.items():
            for qtype, tdata in (m.get("by_question_type") or {}).items():
                if tdata.get("refused") is not None:
                    cited_or_refused = _fmt_count(tdata["refused"])
                    rb = tdata.get("refused_by")
                    if rb and tdata["refused"].get("total", 0) > 0:
                        cited_or_refused += (
                            f" ({rb.get('gate', 0)} gate, {rb.get('model', 0)} model)"
                        )
                else:
                    cited_or_refused = _fmt_count(tdata.get("gold_cited"))
                trow = [
                    model_name,
                    qtype,
                    _fmt_count(tdata.get("gold_retrieved")),
                    cited_or_refused,
                    _fmt_count(tdata.get("partial_refusals")),
                ]
                if has_type_grades:
                    bg = tdata.get("blind_grades")
                    trow.append(
                        f"{bg['correct']}c/{bg['partly']}p/{bg['wrong']}w ({bg['total']})"
                        if bg
                        else "-"
                    )
                lines.append("| " + " | ".join(trow) + " |")

    lines.append("")
    lines.append("## Gray-Zone Judge (unscored)")
    for model_name, m in models_data.items():
        entries = m.get("gray_judge") or []
        if not entries:
            lines.append(f"- {model_name}: (no gray runs)")
            continue
        parts: list[str] = []
        for e in entries:
            if e.get("availability_failure"):
                parts.append(f"r{e['repeat']}: avail_fail ({e.get('error_type')})")
            else:
                prob = e.get("probability")
                prob_str = f"{prob:.2f}" if isinstance(prob, (int, float)) else "n/a"
                parts.append(f"r{e['repeat']}: p={prob_str} ({e.get('decision')}, {e.get('decided_by')})")
        lines.append(f"- {model_name}: " + "; ".join(parts))

    return "\n".join(lines) + "\n"


def build_report(
    *,
    output_dir: Path = OUTPUT_DIR,
    questions: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str]:
    """Compute, save, and return (summary_dict, markdown_text)."""
    results = load_result_files(output_dir)
    if not results:
        raise SystemExit(f"ERROR: No model result files found in {output_dir}.")

    qid_to_type: dict[str, str] = {}
    type_order: list[str] = []
    for q in questions or []:
        qtype = q.get("type")
        if qtype:
            qtype_str = str(qtype)
            qid_to_type[str(q["id"])] = qtype_str
            if qtype_str not in type_order:
                type_order.append(qtype_str)
    for model_name in sorted(results.keys()):
        for item in results[model_name].get("items") or []:
            qtype = item.get("type") or (
                "not_covered" if item.get("group") == GROUP_NOT_COVERED else None
            )
            if qtype:
                qtype_str = str(qtype)
                qid_to_type.setdefault(str(item["id"]), qtype_str)
                if qtype_str not in type_order:
                    type_order.append(qtype_str)

    blind_grades, blind_grades_by_type = _load_blind_grades(output_dir, qid_to_type)
    models_summary: dict[str, dict[str, Any]] = {}
    for model_name in sorted(results.keys()):
        models_summary[model_name] = _summarize_model(
            results[model_name],
            blind_grades.get(model_name),
            qid_to_type=qid_to_type,
            type_order=type_order,
            blind_grades_by_type=blind_grades_by_type.get(model_name),
        )

    summary = {
        "price_table_note": PRICE_TABLE_NOTE,
        "models": models_summary,
    }
    markdown = _render_markdown(summary)

    _atomic_write_json(output_dir / SUMMARY_JSON_NAME, summary)
    _atomic_write_text(output_dir / SUMMARY_MD_NAME, markdown, encoding="utf-8")
    return summary, markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare hosted LLMs on RiskGate RAG and agent tasks.")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run evaluation for one provider/model.")
    run_p.add_argument("--provider", required=True, help="LLM provider (gemini, openai, anthropic).")
    run_p.add_argument("--model", required=True, help="Model name.")
    run_p.add_argument("--repeats", type=int, default=3, help="Number of repeats (default: 3).")
    run_p.add_argument("--rpm", type=float, default=10.0, help="Requests per minute limit (default: 10).")
    run_p.add_argument("--no-agent", action="store_true", help="Skip agent workflow cases.")

    sheet_p = sub.add_parser("sheet", help="Generate blind grading CSV from repeat 1 of all result files.")
    report_p = sub.add_parser("report", help="Generate summary.json and summary.md from all result files.")

    for sub_p in (run_p, sheet_p, report_p):
        sub_p.add_argument(
            "--questions",
            type=Path,
            default=rag_eval.QUESTIONS_FILE,
            help="Path to questions JSON file (default: eval/rag_questions.json).",
        )
        sub_p.add_argument(
            "--out-dir",
            type=Path,
            default=OUTPUT_DIR,
            help="Output directory for results (default: eval/llm_compare).",
        )

    args = parser.parse_args(argv)
    if args.command == "run":
        run_model_eval(
            args.provider,
            args.model,
            repeats=args.repeats,
            rpm=args.rpm,
            output_dir=args.out_dir,
            questions=_load_questions(args.questions),
            agent_cases=[] if args.no_agent else None,
        )
        return 0
    if args.command == "sheet":
        written = generate_blind_sheet(
            output_dir=args.out_dir,
            questions=_load_questions(args.questions),
        )
        return 0 if written else 1
    if args.command == "report":
        _, markdown = build_report(
            output_dir=args.out_dir,
            questions=_load_questions(args.questions),
        )
        print(markdown, end="")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
