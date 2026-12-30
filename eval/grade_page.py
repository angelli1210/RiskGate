from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DEFAULT_PORT = 8765
DEFAULT_SHEET = Path(__file__).resolve().parent / "llm_compare" / "blind_sheet.csv"
REQUIRED_COLUMNS = (
    "question_id",
    "question",
    "reference",
    "label",
    "answer",
    "grade",
    "note",
)
ALLOWED_GRADES = frozenset({"correct", "partly", "wrong", ""})
MAX_BODY_BYTES = 20 * 1024
MAX_NOTE_CHARS = 1000
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_DISPLAY_TRIGGERS = ("=", "+", "-", "@")


def guard_csv_cell(value: Any) -> str:
    """Prefix spreadsheet formula trigger characters with a single quote."""
    text = "" if value is None else str(value)
    if not text:
        return ""
    stripped = text.lstrip(" \t\r\n")
    if text[0] in _FORMULA_PREFIXES or (stripped and stripped[0] in _DISPLAY_TRIGGERS):
        return "'" + text
    return text


def unguard_display(text: str) -> str:
    """Hide a leading quote only when the next non-space character is = + - @."""
    if text.startswith("'"):
        rest = text[1:].lstrip(" \t\r\n")
        if rest and rest[0] in _DISPLAY_TRIGGERS:
            return text[1:]
    return text


def _normalize_grade(raw: str) -> str:
    value = raw.lstrip("'").strip().lower()
    return value if value in ("correct", "partly", "wrong") else ""


def _detect_lineterminator(sheet_path: Path) -> str:
    raw = sheet_path.read_bytes()
    idx = raw.find(b"\n")
    if idx == -1:
        return "\r\n"
    if idx > 0 and raw[idx - 1] == ord("\r"):
        return "\r\n"
    return "\n"


def _read_sheet_raw(sheet_path: Path) -> tuple[list[str], list[dict[str, str]], str]:
    lineterminator = _detect_lineterminator(sheet_path)
    with sheet_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        missing = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")
        rows: list[dict[str, str]] = []
        for row in reader:
            cleaned = {col: ("" if row.get(col) is None else row[col]) for col in fieldnames}
            rows.append(cleaned)
    return fieldnames, rows, lineterminator


def load_rows(sheet_path: Path, lock: threading.Lock | None = None) -> list[dict[str, str]]:
    if lock is not None:
        with lock:
            _, rows, _ = _read_sheet_raw(sheet_path)
    else:
        _, rows, _ = _read_sheet_raw(sheet_path)
    return [
        {
            "question_id": unguard_display(row["question_id"]),
            "question": unguard_display(row["question"]),
            "reference": unguard_display(row["reference"]),
            "label": unguard_display(row["label"]),
            "answer": unguard_display(row["answer"]),
            "grade": _normalize_grade(row["grade"]),
            "note": unguard_display(row["note"]),
        }
        for row in rows
    ]


def save_grade(
    sheet_path: Path,
    lock: threading.Lock,
    question_id: str,
    label: str,
    grade: str,
    note: str,
) -> None:
    with lock:
        fieldnames, rows, lineterminator = _read_sheet_raw(sheet_path)
        target: dict[str, str] | None = None
        for row in rows:
            if (
                unguard_display(row["question_id"]) == question_id
                and unguard_display(row["label"]) == label
            ):
                target = row
                break
        if target is None:
            raise KeyError(f"Unknown row: ({question_id!r}, {label!r})")

        target["grade"] = grade
        target["note"] = guard_csv_cell(note)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8-sig",
                newline="",
                dir=sheet_path.parent,
                prefix=f".{sheet_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                writer = csv.DictWriter(
                    tmp,
                    fieldnames=fieldnames,
                    lineterminator=lineterminator,
                )
                writer.writeheader()
                writer.writerows(rows)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, sheet_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>답변 채점</title>
<style>
:root {
  color-scheme: light dark;
  --bg: #f6f7f9;
  --surface: #ffffff;
  --surface-alt: #f0f4f8;
  --text: #181c20;
  --muted: #525d69;
  --border: #cfd7df;
  --border-strong: #8d9aa8;
  --focus: #0b57d0;
  --focus-ring: rgba(11, 87, 208, 0.22);
  --code-bg: #ebeef2;
  --ok-text: #115e3b;
  --ok-bg: #e6f5ec;
  --ok-border: #198754;
  --part-text: #7a4600;
  --part-bg: #fff3d6;
  --part-border: #c27803;
  --bad-text: #9b1c1c;
  --bad-bg: #fdeaea;
  --bad-border: #cf222e;
  --done-bg: #dff3e8;
  --done-border: #198754;
  --done-text: #0f5132;
  --chip-done-bg: #e6f5ec;
  --chip-done-border: #198754;
  --chip-active-bg: #0b57d0;
  --chip-active-text: #ffffff;
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #111418;
    --surface: #1a1f26;
    --surface-alt: #212832;
    --text: #eef2f6;
    --muted: #aeb8c4;
    --border: #36404d;
    --border-strong: #6c7a89;
    --focus: #7ab3ff;
    --focus-ring: rgba(122, 179, 255, 0.28);
    --code-bg: #27303b;
    --ok-text: #8ee6b3;
    --ok-bg: #153626;
    --ok-border: #3fb975;
    --part-text: #ffd07a;
    --part-bg: #3b2c12;
    --part-border: #e09f24;
    --bad-text: #ff9c9c;
    --bad-bg: #3e191c;
    --bad-border: #ef5b67;
    --done-bg: #153626;
    --done-border: #3fb975;
    --done-text: #b7f2ce;
    --chip-done-bg: #163325;
    --chip-done-border: #3fb975;
    --chip-active-bg: #58a0ff;
    --chip-active-text: #0b121c;
  }
}

*, *::before, *::after {
  box-sizing: border-box;
}

html {
  font-size: 16px;
}

body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: system-ui, -apple-system, "Segoe UI", "Malgun Gothic", "Apple SD Gothic Neo", sans-serif;
  font-size: 1rem;
  line-height: 1.6;
}

button, input {
  font: inherit;
  color: inherit;
}

button {
  min-height: 44px;
  cursor: pointer;
}

button:focus-visible,
input:focus-visible,
.card:focus-visible {
  outline: 3px solid var(--focus);
  outline-offset: 2px;
}

.sticky-bar {
  position: sticky;
  top: 0;
  z-index: 10;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}

.bar-inner,
.container {
  max-width: 860px;
  margin: 0 auto;
  padding-left: 16px;
  padding-right: 16px;
}

.bar-inner {
  padding-top: 10px;
  padding-bottom: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.progress {
  font-weight: 700;
  font-size: 1.05rem;
}

.rule-box {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 12px;
  font-size: 0.95rem;
  line-height: 1.5;
}

.done-banner {
  background: var(--done-bg);
  border: 2px solid var(--done-border);
  color: var(--done-text);
  border-radius: 8px;
  padding: 10px 14px;
  font-weight: 700;
}

.global-error {
  background: var(--bad-bg);
  border: 2px solid var(--bad-border);
  color: var(--bad-text);
  border-radius: 8px;
  padding: 10px 14px;
  font-weight: 600;
}

.container {
  padding-top: 16px;
  padding-bottom: 40px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.nav-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.nav-btn {
  background: var(--surface);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 8px 16px;
  font-weight: 600;
}

.nav-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.chip {
  min-width: 44px;
  min-height: 44px;
  padding: 4px 10px;
  border-radius: 8px;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 3px;
}

.chip.is-complete {
  background: var(--chip-done-bg);
  border-color: var(--chip-done-border);
  color: var(--ok-text);
}

.chip.is-current {
  background: var(--chip-active-bg);
  border-color: var(--chip-active-bg);
  color: var(--chip-active-text);
}

.shortcut-hint {
  margin: 0;
  color: var(--muted);
  font-size: 0.9rem;
}

.question-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
}

.question-heading {
  margin: 0 0 8px 0;
  font-size: 1.1rem;
  color: var(--muted);
}

.question-text {
  margin: 0;
  font-size: 1.15rem;
  font-weight: 600;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  word-break: break-word;
}

.ref-box {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-left: 4px solid var(--focus);
  border-radius: 10px;
  padding: 16px;
}

.ref-heading {
  margin: 0 0 8px 0;
  font-size: 1rem;
  font-weight: 700;
}

.ref-body {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  word-break: break-word;
}

.cards {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.card {
  background: var(--surface);
  border: 2px solid var(--border);
  border-radius: 12px;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.card:focus-within {
  border-color: var(--focus);
  box-shadow: 0 0 0 2px var(--focus-ring);
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.card-title-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.card-title {
  margin: 0;
  font-size: 1.1rem;
  font-weight: 700;
}

.choice-badge {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 0.9rem;
  font-weight: 700;
  border: 1px solid var(--border);
}

.choice-none {
  color: var(--muted);
  background: var(--surface-alt);
}

.choice-correct {
  color: var(--ok-text);
  background: var(--ok-bg);
  border-color: var(--ok-border);
}

.choice-partly {
  color: var(--part-text);
  background: var(--part-bg);
  border-color: var(--part-border);
}

.choice-wrong {
  color: var(--bad-text);
  background: var(--bad-bg);
  border-color: var(--bad-border);
}

.status-badge {
  font-size: 0.9rem;
  font-weight: 600;
}

.status-saved {
  color: var(--ok-text);
}

.status-unsaved {
  color: var(--bad-text);
}

.status-saving,
.status-ungraded {
  color: var(--muted);
}

.answer-body {
  overflow-wrap: anywhere;
  word-break: break-word;
}

.answer-body p {
  margin: 0 0 10px 0;
  white-space: pre-wrap;
}

.answer-body p:last-child,
.answer-body ul:last-child,
.answer-body ol:last-child {
  margin-bottom: 0;
}

.answer-body ul,
.answer-body ol {
  margin: 0 0 10px 0;
  padding-left: 1.4em;
}

.answer-body li {
  margin-bottom: 4px;
  white-space: pre-wrap;
}

.answer-body code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.92em;
  background: var(--code-bg);
  padding: 1px 5px;
  border-radius: 4px;
  overflow-wrap: anywhere;
  word-break: break-word;
}

.grade-group {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}

.grade-btn {
  min-height: 50px;
  padding: 10px 8px;
  border-radius: 10px;
  border: 2px solid var(--border-strong);
  background: var(--surface);
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
}

.key-tag {
  font-size: 0.85rem;
  padding: 1px 6px;
  border-radius: 4px;
  border: 1px solid var(--border-strong);
  opacity: 0.85;
}

.grade-btn.is-selected.grade-correct {
  background: var(--ok-bg);
  border-color: var(--ok-border);
  color: var(--ok-text);
  border-width: 3px;
}

.grade-btn.is-selected.grade-partly {
  background: var(--part-bg);
  border-color: var(--part-border);
  color: var(--part-text);
  border-width: 3px;
}

.grade-btn.is-selected.grade-wrong {
  background: var(--bad-bg);
  border-color: var(--bad-border);
  color: var(--bad-text);
  border-width: 3px;
}

.grade-btn.is-selected.is-unsaved {
  border-style: dashed;
}

.note-row {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.note-input {
  width: 100%;
  min-height: 44px;
  padding: 8px 12px;
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  background: var(--bg);
  font-size: 1rem;
}

.note-count {
  font-size: 0.85rem;
  color: var(--muted);
  text-align: right;
}

.card-error {
  background: var(--bad-bg);
  border: 1px solid var(--bad-border);
  color: var(--bad-text);
  border-radius: 8px;
  padding: 10px 12px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.card-error[hidden] {
  display: none;
}

.retry-btn {
  min-height: 44px;
  padding: 6px 14px;
  border-radius: 8px;
  border: 2px solid var(--bad-border);
  background: var(--surface);
  color: var(--bad-text);
  font-weight: 700;
}

@media (max-width: 480px) {
  .bar-inner,
  .container {
    padding-left: 12px;
    padding-right: 12px;
  }
  .card {
    padding: 14px 12px;
  }
  .grade-btn {
    padding: 8px 4px;
    gap: 4px;
  }
  .key-tag {
    display: none;
  }
}
</style>
</head>
<body>
  <header class="sticky-bar" aria-label="진행 상황 및 채점 기준">
    <div class="bar-inner">
      <div id="progress" class="progress" aria-live="polite">불러오는 중...</div>
      <div class="rule-box" role="note">맞음: 질문에 답했고 정답 기준의 핵심이 들어 있음 · 부분: 핵심이 일부 빠졌거나, 정답 기준과 어긋나는 내용이 조금 섞임 · 틀림: 핵심이 정답 기준과 어긋나거나 질문에 답하지 않음. 어긋나지 않는 추가 설명, 길이, 꾸밈은 점수에 넣지 않음.</div>
      <div id="done-banner" class="done-banner" role="status" aria-live="polite" hidden>채점 끝. 이 창을 닫고 Claude에게 '채점 끝'이라고 말하세요.</div>
      <div id="global-error" class="global-error" role="alert" hidden></div>
    </div>
  </header>

  <main class="container">
    <div class="nav-row">
      <button type="button" id="prev-top" class="nav-btn">← 이전 질문</button>
      <button type="button" id="next-top" class="nav-btn">다음 질문 →</button>
    </div>

    <nav id="chips" class="chips" aria-label="질문 목록"></nav>
    <p class="shortcut-hint">단축키: 카드에 포커스 후 1(맞음) · 2(부분) · 3(틀림), ← / → 질문 이동 (메모 입력 중 제외)</p>

    <section class="question-box" aria-labelledby="question-heading">
      <h1 id="question-heading" class="question-heading"></h1>
      <div id="question-text" class="question-text" lang="en"></div>
    </section>

    <section class="ref-box" aria-labelledby="ref-heading">
      <h2 id="ref-heading" class="ref-heading">정답 기준 (문서에서 뽑은 핵심)</h2>
      <div id="ref-text" class="ref-body" lang="en"></div>
    </section>

    <section id="cards" class="cards" aria-label="답변 목록"></section>

    <div class="nav-row">
      <button type="button" id="prev-bottom" class="nav-btn">← 이전 질문</button>
      <button type="button" id="next-bottom" class="nav-btn">다음 질문 →</button>
    </div>
  </main>

<script>
(function () {
  "use strict";

  const GRADE_META = [
    { value: "correct", label: "맞음", key: "1" },
    { value: "partly", label: "부분", key: "2" },
    { value: "wrong", label: "틀림", key: "3" },
  ];
  const GRADE_LABELS = { correct: "맞음", partly: "부분", wrong: "틀림" };
  const MAX_NOTE_CHARS = 1000;

  const progressEl = document.getElementById("progress");
  const doneBanner = document.getElementById("done-banner");
  const globalError = document.getElementById("global-error");
  const chipsEl = document.getElementById("chips");
  const questionHeading = document.getElementById("question-heading");
  const questionText = document.getElementById("question-text");
  const refText = document.getElementById("ref-text");
  const cardsEl = document.getElementById("cards");
  const prevTop = document.getElementById("prev-top");
  const nextTop = document.getElementById("next-top");
  const prevBottom = document.getElementById("prev-bottom");
  const nextBottom = document.getElementById("next-bottom");

  let questions = [];
  let allItems = [];
  let currentIndex = 0;
  let saveQueue = Promise.resolve();
  let cardViews = new Map();

  function unguardDisplay(text) {
    if (typeof text !== "string" || !text.startsWith("'")) {
      return text || "";
    }
    const rest = text.slice(1).replace(/^[ \t\r\n]+/, "");
    if (rest && "=+-@".includes(rest[0])) {
      return text.slice(1);
    }
    return text;
  }

  function itemKey(item) {
    return item.question_id + "\u0000" + item.label;
  }

  function appendInline(parent, text) {
    const re = /`([^`\n]+)`|\*\*([^*\n]+)\*\*/g;
    let last = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) {
        parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      }
      if (m[1] !== undefined) {
        const code = document.createElement("code");
        code.textContent = m[1];
        parent.appendChild(code);
      } else {
        const strong = document.createElement("strong");
        strong.textContent = m[2];
        parent.appendChild(strong);
      }
      last = re.lastIndex;
    }
    if (last < text.length) {
      parent.appendChild(document.createTextNode(text.slice(last)));
    }
  }

  function renderFormattedText(container, rawText) {
    container.textContent = "";
    const normalized = (rawText || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    if (!normalized) {
      return;
    }
    const lines = normalized.split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (line.trim() === "") {
        i += 1;
        continue;
      }
      if (/^\s*[-*•]\s+/.test(line)) {
        const ul = document.createElement("ul");
        while (i < lines.length) {
          const m = lines[i].match(/^\s*[-*•]\s+(.*)$/);
          if (!m) break;
          const li = document.createElement("li");
          appendInline(li, m[1]);
          ul.appendChild(li);
          i += 1;
        }
        container.appendChild(ul);
        continue;
      }
      if (/^\s*\d+\.\s+/.test(line)) {
        const ol = document.createElement("ol");
        while (i < lines.length) {
          const m = lines[i].match(/^\s*\d+\.\s+(.*)$/);
          if (!m) break;
          const li = document.createElement("li");
          appendInline(li, m[1]);
          ol.appendChild(li);
          i += 1;
        }
        container.appendChild(ol);
        continue;
      }
      const p = document.createElement("p");
      let first = true;
      while (i < lines.length) {
        const cur = lines[i];
        if (cur.trim() === "" || /^\s*[-*•]\s+/.test(cur) || /^\s*\d+\.\s+/.test(cur)) {
          break;
        }
        if (!first) {
          p.appendChild(document.createElement("br"));
        }
        appendInline(p, cur);
        first = false;
        i += 1;
      }
      container.appendChild(p);
    }
  }

  function isItemUnsaved(item) {
    return (
      item.status === "error" ||
      item.status === "unsaved" ||
      item.grade !== item.savedGrade ||
      item.note !== item.savedNote
    );
  }

  function isQuestionComplete(q) {
    return (
      q.items.length > 0 &&
      q.items.every(function (it) {
        return it.savedGrade !== "" && !isItemUnsaved(it);
      })
    );
  }

  function updateProgressAndChips() {
    const totalAnswers = allItems.length;
    const gradedCount = allItems.filter(function (it) {
      return it.savedGrade !== "";
    }).length;
    const anyUnsaved = allItems.some(function (it) {
      return isItemUnsaved(it) || it.status === "saving";
    });

    if (questions.length === 0) {
      progressEl.textContent = "0 / 0 질문, 0 / 0 답변 채점함";
      doneBanner.hidden = true;
      return;
    }

    progressEl.textContent =
      (currentIndex + 1) +
      " / " +
      questions.length +
      " 질문, " +
      gradedCount +
      " / " +
      totalAnswers +
      " 답변 채점함";

    doneBanner.hidden = !(totalAnswers > 0 && gradedCount === totalAnswers && !anyUnsaved);

    const chipButtons = chipsEl.querySelectorAll(".chip");
    chipButtons.forEach(function (btn, idx) {
      const q = questions[idx];
      const complete = isQuestionComplete(q);
      const doneInQ = q.items.filter(function (it) {
        return it.savedGrade !== "";
      }).length;
      btn.textContent = complete ? (idx + 1) + " ✓" : String(idx + 1);
      btn.classList.toggle("is-complete", complete);
      btn.classList.toggle("is-current", idx === currentIndex);
      if (idx === currentIndex) {
        btn.setAttribute("aria-current", "step");
      } else {
        btn.removeAttribute("aria-current");
      }
      btn.setAttribute(
        "aria-label",
        "질문 " + (idx + 1) + " (" + doneInQ + "/" + q.items.length + (complete ? ", 완료)" : ")")
      );
    });

    const atStart = currentIndex <= 0;
    const atEnd = currentIndex >= questions.length - 1;
    prevTop.disabled = atStart;
    prevBottom.disabled = atStart;
    nextTop.disabled = atEnd;
    nextBottom.disabled = atEnd;
  }

  function updateCardUI(item) {
    const view = cardViews.get(itemKey(item));
    if (!view) {
      return;
    }
    const unsaved = isItemUnsaved(item);
    view.buttons.forEach(function (entry) {
      const active = item.grade === entry.meta.value;
      entry.btn.setAttribute("aria-pressed", active ? "true" : "false");
      entry.btn.classList.toggle("is-selected", active);
      entry.btn.classList.toggle("is-unsaved", active && unsaved);
      entry.labelEl.textContent = active ? "✓ " + entry.meta.label : entry.meta.label;
    });

    if (item.grade) {
      view.choiceBadge.textContent = "✓ " + GRADE_LABELS[item.grade];
      view.choiceBadge.className = "choice-badge choice-" + item.grade;
    } else {
      view.choiceBadge.textContent = "미선택";
      view.choiceBadge.className = "choice-badge choice-none";
    }

    if (item.status === "saving") {
      view.statusEl.textContent = "저장 중...";
      view.statusEl.className = "status-badge status-saving";
    } else if (item.status === "error" || item.status === "unsaved" || unsaved) {
      view.statusEl.textContent = "저장 안 됨";
      view.statusEl.className = "status-badge status-unsaved";
    } else if (item.status === "saved") {
      view.statusEl.textContent = "저장됨";
      view.statusEl.className = "status-badge status-saved";
    } else {
      view.statusEl.textContent = "저장 안 됨";
      view.statusEl.className = "status-badge status-ungraded";
    }

    if (item.status === "error" && item.errorMessage) {
      view.errorText.textContent = item.errorMessage;
      view.errorBox.hidden = false;
    } else {
      view.errorText.textContent = "";
      view.errorBox.hidden = true;
    }

    if (item.note.length >= 700) {
      view.noteCountEl.textContent = item.note.length + " / " + MAX_NOTE_CHARS;
      view.noteCountEl.hidden = false;
    } else {
      view.noteCountEl.hidden = true;
    }
  }

  function persistItem(item) {
    const view = cardViews.get(itemKey(item));
    if (view && view.noteTimer) {
      clearTimeout(view.noteTimer);
      view.noteTimer = null;
    }

    const reqSeq = ++item.seq;
    const payload = {
      question_id: item.question_id,
      label: item.label,
      grade: item.grade,
      note: item.note,
    };

    item.status = "saving";
    item.errorMessage = "";
    updateCardUI(item);
    updateProgressAndChips();

    saveQueue = saveQueue
      .catch(function () {})
      .then(async function () {
        try {
          const res = await fetch("/grade", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          let data = {};
          try {
            data = await res.json();
          } catch (_err) {
            data = {};
          }

          if (item.seq !== reqSeq) {
            if (res.ok) {
              item.savedGrade = payload.grade;
              item.savedNote = payload.note;
              updateProgressAndChips();
            }
            return;
          }

          if (res.ok) {
            item.savedGrade = payload.grade;
            item.savedNote = payload.note;
            item.status = "saved";
            item.errorMessage = "";
          } else if (res.status === 409) {
            item.status = "error";
            item.errorMessage =
              data.message ||
              "CSV 파일이 Excel 등 다른 프로그램에서 열려 있어 저장하지 못했습니다. 파일을 닫은 뒤 '다시 저장'을 누르세요.";
          } else {
            item.status = "error";
            item.errorMessage =
              data.message || "저장에 실패했습니다 (오류 코드 " + res.status + ").";
          }
        } catch (_netErr) {
          if (item.seq !== reqSeq) {
            return;
          }
          item.status = "error";
          item.errorMessage =
            "서버와 연결하지 못해 저장하지 못했습니다. 서버 상태를 확인한 뒤 다시 시도하세요.";
        }
        updateCardUI(item);
        updateProgressAndChips();
      });
  }

  function toggleGrade(item, gradeValue) {
    item.grade = item.grade === gradeValue ? "" : gradeValue;
    persistItem(item);
  }

  function flushPendingNotes() {
    cardViews.forEach(function (view) {
      if (view.noteTimer) {
        clearTimeout(view.noteTimer);
        view.noteTimer = null;
        if (view.item.note !== view.item.savedNote) {
          persistItem(view.item);
        }
      }
    });
  }

  function renderChips() {
    chipsEl.textContent = "";
    questions.forEach(function (_q, idx) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.addEventListener("click", function () {
        goToQuestion(idx);
      });
      chipsEl.appendChild(btn);
    });
  }

  function buildCard(item) {
    const card = document.createElement("section");
    card.className = "card";
    card.tabIndex = 0;
    card.dataset.itemKey = itemKey(item);
    card.setAttribute("aria-label", "답변 " + item.label);

    const header = document.createElement("div");
    header.className = "card-header";

    const titleWrap = document.createElement("div");
    titleWrap.className = "card-title-wrap";

    const title = document.createElement("h3");
    title.className = "card-title";
    title.textContent = "답변 " + item.label;

    const choiceBadge = document.createElement("span");
    choiceBadge.className = "choice-badge choice-none";

    titleWrap.appendChild(title);
    titleWrap.appendChild(choiceBadge);

    const statusEl = document.createElement("span");
    statusEl.className = "status-badge";
    statusEl.setAttribute("aria-live", "polite");

    header.appendChild(titleWrap);
    header.appendChild(statusEl);

    const answerBody = document.createElement("div");
    answerBody.className = "answer-body";
    answerBody.lang = "en";
    renderFormattedText(answerBody, item.answer);

    const gradeGroup = document.createElement("div");
    gradeGroup.className = "grade-group";
    gradeGroup.setAttribute("role", "group");
    gradeGroup.setAttribute("aria-label", "답변 " + item.label + " 채점");

    const buttons = GRADE_META.map(function (meta) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "grade-btn grade-" + meta.value;
      btn.setAttribute("aria-pressed", "false");

      const keyTag = document.createElement("span");
      keyTag.className = "key-tag";
      keyTag.setAttribute("aria-hidden", "true");
      keyTag.textContent = meta.key;

      const labelEl = document.createElement("span");
      labelEl.textContent = meta.label;

      btn.appendChild(keyTag);
      btn.appendChild(labelEl);
      btn.addEventListener("click", function () {
        toggleGrade(item, meta.value);
      });
      gradeGroup.appendChild(btn);
      return { meta: meta, btn: btn, labelEl: labelEl };
    });

    const noteRow = document.createElement("div");
    noteRow.className = "note-row";

    const noteInput = document.createElement("input");
    noteInput.type = "text";
    noteInput.className = "note-input";
    noteInput.maxLength = MAX_NOTE_CHARS;
    noteInput.placeholder = "한 줄 메모 (선택)";
    noteInput.setAttribute("aria-label", "답변 " + item.label + " 메모");
    noteInput.value = item.note;

    const noteCountEl = document.createElement("div");
    noteCountEl.className = "note-count";
    noteCountEl.hidden = true;

    noteRow.appendChild(noteInput);
    noteRow.appendChild(noteCountEl);

    const errorBox = document.createElement("div");
    errorBox.className = "card-error";
    errorBox.setAttribute("role", "alert");
    errorBox.hidden = true;

    const errorText = document.createElement("span");
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "retry-btn";
    retryBtn.textContent = "다시 저장";
    retryBtn.addEventListener("click", function () {
      persistItem(item);
    });

    errorBox.appendChild(errorText);
    errorBox.appendChild(retryBtn);

    card.appendChild(header);
    card.appendChild(answerBody);
    card.appendChild(gradeGroup);
    card.appendChild(noteRow);
    card.appendChild(errorBox);

    const view = {
      item: item,
      card: card,
      buttons: buttons,
      choiceBadge: choiceBadge,
      statusEl: statusEl,
      noteInput: noteInput,
      noteCountEl: noteCountEl,
      errorBox: errorBox,
      errorText: errorText,
      retryBtn: retryBtn,
      noteTimer: null,
    };

    noteInput.addEventListener("input", function () {
      item.note = noteInput.value;
      if (item.note !== item.savedNote || item.grade !== item.savedGrade) {
        item.status = "unsaved";
      }
      updateCardUI(item);
      updateProgressAndChips();
      if (view.noteTimer) {
        clearTimeout(view.noteTimer);
      }
      view.noteTimer = setTimeout(function () {
        view.noteTimer = null;
        if (item.note !== item.savedNote) {
          persistItem(item);
        }
      }, 600);
    });

    noteInput.addEventListener("blur", function () {
      if (view.noteTimer) {
        clearTimeout(view.noteTimer);
        view.noteTimer = null;
      }
      if (item.note !== item.savedNote) {
        persistItem(item);
      }
    });

    noteInput.addEventListener("keydown", function (e) {
      if (e.isComposing) {
        return;
      }
      if (e.key === "Enter") {
        e.preventDefault();
        if (view.noteTimer) {
          clearTimeout(view.noteTimer);
          view.noteTimer = null;
        }
        persistItem(item);
      } else if (e.key === "Escape") {
        noteInput.blur();
      }
    });

    cardViews.set(itemKey(item), view);
    updateCardUI(item);
    return card;
  }

  function renderQuestion() {
    cardViews.clear();
    cardsEl.textContent = "";

    if (questions.length === 0) {
      questionHeading.textContent = "질문 없음";
      questionText.textContent = "";
      refText.textContent = "";
      updateProgressAndChips();
      return;
    }

    const q = questions[currentIndex];
    questionHeading.textContent = "질문 " + (currentIndex + 1) + " (" + q.question_id + ")";
    questionText.textContent = q.question;
    refText.textContent = q.reference;

    q.items.forEach(function (item) {
      cardsEl.appendChild(buildCard(item));
    });
    updateProgressAndChips();
  }

  function goToQuestion(index) {
    if (index < 0 || index >= questions.length) {
      return;
    }
    flushPendingNotes();
    currentIndex = index;
    renderQuestion();
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  function handlePrev() {
    goToQuestion(currentIndex - 1);
  }

  function handleNext() {
    goToQuestion(currentIndex + 1);
  }

  prevTop.addEventListener("click", handlePrev);
  prevBottom.addEventListener("click", handlePrev);
  nextTop.addEventListener("click", handleNext);
  nextBottom.addEventListener("click", handleNext);

  document.addEventListener("keydown", function (e) {
    if (e.isComposing || e.ctrlKey || e.metaKey || e.altKey) {
      return;
    }
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" ||
        active.tagName === "TEXTAREA" ||
        active.isContentEditable)
    ) {
      return;
    }
    if (e.key === "ArrowLeft") {
      if (currentIndex > 0) {
        e.preventDefault();
        goToQuestion(currentIndex - 1);
      }
      return;
    }
    if (e.key === "ArrowRight") {
      if (currentIndex < questions.length - 1) {
        e.preventDefault();
        goToQuestion(currentIndex + 1);
      }
      return;
    }
    if (e.key === "1" || e.key === "2" || e.key === "3") {
      const cardEl = active && active.closest ? active.closest(".card") : null;
      if (!cardEl) {
        return;
      }
      const view = cardViews.get(cardEl.dataset.itemKey);
      if (!view) {
        return;
      }
      e.preventDefault();
      const value = e.key === "1" ? "correct" : e.key === "2" ? "partly" : "wrong";
      toggleGrade(view.item, value);
    }
  });

  window.addEventListener("beforeunload", function (e) {
    const pending = allItems.some(function (it) {
      return isItemUnsaved(it) || it.status === "saving";
    });
    if (pending) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  async function init() {
    try {
      const res = await fetch("/data", { cache: "no-store" });
      if (!res.ok) {
        let msg = "데이터를 불러오지 못했습니다 (오류 코드 " + res.status + ").";
        try {
          const errData = await res.json();
          if (errData && errData.message) msg = errData.message;
        } catch (_err) {}
        throw new Error(msg);
      }
      const data = await res.json();
      const rows = Array.isArray(data.rows) ? data.rows : [];
      const byQid = new Map();

      rows.forEach(function (row) {
        const qid = unguardDisplay(row.question_id || "");
        const grade = row.grade || "";
        const note = unguardDisplay(row.note || "");
        const item = {
          question_id: qid,
          label: unguardDisplay(row.label || ""),
          answer: unguardDisplay(row.answer || ""),
          grade: grade,
          note: note,
          savedGrade: grade,
          savedNote: note,
          status: grade || note ? "saved" : "ungraded",
          errorMessage: "",
          seq: 0,
        };
        allItems.push(item);

        let q = byQid.get(qid);
        if (!q) {
          q = {
            question_id: qid,
            question: unguardDisplay(row.question || ""),
            reference: unguardDisplay(row.reference || ""),
            items: [],
          };
          byQid.set(qid, q);
          questions.push(q);
        }
        q.items.push(item);
      });

      renderChips();
      const firstIncomplete = questions.findIndex(function (q) {
        return !isQuestionComplete(q);
      });
      currentIndex = firstIncomplete >= 0 ? firstIncomplete : 0;
      renderQuestion();
    } catch (err) {
      globalError.textContent = err instanceof Error ? err.message : "데이터를 불러오지 못했습니다.";
      globalError.hidden = false;
      progressEl.textContent = "불러오기 실패";
    }
  }

  init();
})();
</script>
</body>
</html>
"""


class GradeServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], sheet_path: Path) -> None:
        self.sheet_path = sheet_path
        self.lock = threading.Lock()
        super().__init__(server_address, GradeHandler)


class GradeHandler(BaseHTTPRequestHandler):
    server: GradeServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _allowed_hosts(self) -> set[str]:
        port = self.server.server_port
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _allowed_origins(self) -> set[str]:
        port = self.server.server_port
        return {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    def _check_host(self) -> bool:
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1:
            return False
        return hosts[0].strip().lower() in self._allowed_hosts()

    def _check_origin(self) -> bool:
        origins = self.headers.get_all("Origin") or []
        if not origins:
            return True
        if len(origins) != 1:
            return False
        return origins[0].strip().lower() in self._allowed_origins()

    def _check_json_content_type(self) -> bool:
        cts = self.headers.get_all("Content-Type") or []
        if len(cts) != 1:
            return False
        media_type = cts[0].split(";", 1)[0].strip().lower()
        return media_type == "application/json"

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:
        if not self._check_host():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_host"})
            return

        path = urlsplit(self.path).path
        if path == "/":
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                HTML_PAGE.encode("utf-8"),
                extra_headers={
                    "Content-Security-Policy": (
                        "default-src 'none'; "
                        "style-src 'unsafe-inline'; "
                        "script-src 'unsafe-inline'; "
                        "connect-src 'self'; "
                        "base-uri 'none'; "
                        "form-action 'none'; "
                        "frame-ancestors 'none'"
                    )
                },
            )
            return

        if path == "/data":
            try:
                rows = load_rows(self.server.sheet_path, self.server.lock)
            except PermissionError:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error": "csv_locked",
                        "message": "CSV 파일이 다른 프로그램에서 열려 있어 읽지 못했습니다. 파일을 닫고 새로고침하세요.",
                    },
                )
                return
            except OSError:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "read_failed", "message": "CSV 파일을 읽지 못했습니다."},
                )
                return
            self._send_json(HTTPStatus.OK, {"rows": rows})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:
        if not self._check_host():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_host"})
            return

        path = urlsplit(self.path).path
        if path != "/grade":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return

        if not self._check_origin():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_origin"})
            return

        if not self._check_json_content_type():
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "invalid_content_type"})
            return

        if self.headers.get("Transfer-Encoding"):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "unsupported_transfer_encoding"})
            return

        cl_headers = self.headers.get_all("Content-Length") or []
        if len(cl_headers) != 1:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return
        try:
            content_length = int(cl_headers[0].strip())
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return
        if content_length < 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return
        if content_length > MAX_BODY_BYTES:
            self.close_connection = True
            self._send_json(413, {"error": "body_too_large"})
            return

        raw_body = self.rfile.read(content_length)
        if len(raw_body) > MAX_BODY_BYTES:
            self.close_connection = True
            self._send_json(413, {"error": "body_too_large"})
            return

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return

        if not isinstance(payload, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_payload"})
            return

        question_id = payload.get("question_id")
        label = payload.get("label")
        grade = payload.get("grade")
        note = payload.get("note", "")

        if not isinstance(question_id, str) or not question_id.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_question_id"})
            return
        if not isinstance(label, str) or not label.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_label"})
            return
        if not isinstance(grade, str) or grade not in ALLOWED_GRADES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_grade"})
            return
        if not isinstance(note, str):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_note"})
            return
        if len(note) > MAX_NOTE_CHARS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "note_too_long"})
            return

        try:
            save_grade(
                self.server.sheet_path,
                self.server.lock,
                question_id,
                label,
                grade,
                note,
            )
        except KeyError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown_row"})
            return
        except PermissionError:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": "csv_locked",
                    "message": "CSV 파일이 Excel 등 다른 프로그램에서 열려 있어 저장하지 못했습니다. 파일을 닫은 뒤 '다시 저장'을 누르세요.",
                },
            )
            return
        except OSError:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "write_failed", "message": "파일 저장 중 오류가 발생했습니다."},
            )
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "question_id": question_id,
                "label": label,
                "grade": grade,
                "note": note,
            },
        )


def create_server(sheet_path: Path, port: int = DEFAULT_PORT) -> GradeServer:
    return GradeServer(("127.0.0.1", port), sheet_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local blind grading server.")
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port on 127.0.0.1 (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--sheet",
        type=Path,
        default=DEFAULT_SHEET,
        help="Path to the grading CSV sheet.",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open the web browser automatically.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sheet_path = args.sheet.resolve()
    if not sheet_path.is_file():
        print(f"CSV file not found: {sheet_path}", file=sys.stderr)
        return 1
    try:
        load_rows(sheet_path)
    except (OSError, ValueError) as exc:
        print(f"Cannot load CSV file: {exc}", file=sys.stderr)
        return 1

    server = create_server(sheet_path, port=args.port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Serving grading page at {url} (Ctrl+C to stop)")
    if not args.no_open:
        opener = threading.Timer(0.2, webbrowser.open, args=(url,))
        opener.daemon = True
        opener.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
