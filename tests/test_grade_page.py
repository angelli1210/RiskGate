from __future__ import annotations

import csv
import http.client
import json
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import grade_page

COLUMNS = ["question_id", "question", "reference", "label", "answer", "grade", "note"]


def _write_sheet(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _read_sheet_raw(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _sample_rows() -> list[dict[str, str]]:
    return [
        {
            "question_id": "q1",
            "question": "What are the two criteria?",
            "reference": "Criterion 1: accuracy.\nCriterion 2: completeness, \"quoted\" — 5 µg/mL.",
            "label": "A",
            "answer": "'- First point\n- Second point with `code`",
            "grade": "",
            "note": "",
        },
        {
            "question_id": "q1",
            "question": "What are the two criteria?",
            "reference": "Criterion 1: accuracy.\nCriterion 2: completeness, \"quoted\" — 5 µg/mL.",
            "label": "B",
            "answer": "'  =SUM(A1:A2)",
            "grade": "",
            "note": "",
        },
        {
            "question_id": "q1",
            "question": "What are the two criteria?",
            "reference": "Criterion 1: accuracy.\nCriterion 2: completeness, \"quoted\" — 5 µg/mL.",
            "label": "C",
            "answer": "'Quoted opening stays quoted",
            "grade": "",
            "note": "",
        },
        {
            "question_id": "q1",
            "question": "What are the two criteria?",
            "reference": "Criterion 1: accuracy.\nCriterion 2: completeness, \"quoted\" — 5 µg/mL.",
            "label": "D",
            "answer": "Plain answer D",
            "grade": "partly",
            "note": "' - existing guarded note",
        },
        {
            "question_id": "q2",
            "question": "Second question?",
            "reference": "Reference for question two.",
            "label": "A",
            "answer": "Answer 2A",
            "grade": "",
            "note": "",
        },
        {
            "question_id": "q2",
            "question": "Second question?",
            "reference": "Reference for question two.",
            "label": "B",
            "answer": "Answer 2B",
            "grade": "",
            "note": "",
        },
        {
            "question_id": "q2",
            "question": "Second question?",
            "reference": "Reference for question two.",
            "label": "C",
            "answer": "Answer 2C",
            "grade": "",
            "note": "",
        },
        {
            "question_id": "q2",
            "question": "Second question?",
            "reference": "Reference for question two.",
            "label": "D",
            "answer": "Answer 2D",
            "grade": "",
            "note": "",
        },
    ]


@contextmanager
def _running_server(sheet_path: Path) -> Iterator[int]:
    server = grade_page.create_server(sheet_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=dict(headers or {}))
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def _post_json(
    port: int,
    payload: Any,
    path: str = "/grade",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    body = json.dumps(payload).encode("utf-8")
    return _request(port, "POST", path, body=body, headers=hdrs)


def test_save_changes_only_one_row_and_preserves_other_cells_and_formula_guard(tmp_path: Path) -> None:
    sheet = tmp_path / "blind_sheet.csv"
    original_rows = _sample_rows()
    _write_sheet(sheet, original_rows)
    assert sheet.read_bytes().startswith(b"\xef\xbb\xbf")

    with _running_server(sheet) as port:
        status, _, body = _post_json(
            port,
            {
                "question_id": "q1",
                "label": "A",
                "grade": "correct",
                "note": "  =SUM(1,2)",
                "answer": "SHOULD BE IGNORED",
                "question": "SHOULD BE IGNORED",
                "reference": "SHOULD BE IGNORED",
            },
        )
        assert status == 200
        assert json.loads(body.decode("utf-8"))["ok"] is True

        # Check UTF-8-SIG encoding, column order, row order, and exact cell preservation.
        assert sheet.read_bytes().startswith(b"\xef\xbb\xbf")
        fieldnames, saved_rows = _read_sheet_raw(sheet)
        assert fieldnames == COLUMNS
        assert len(saved_rows) == len(original_rows)

        for idx, (before, after) in enumerate(zip(original_rows, saved_rows)):
            if idx == 0:
                assert after["grade"] == "correct"
                assert after["note"] == "'  =SUM(1,2)"
                for col in ("question_id", "question", "reference", "label", "answer"):
                    assert after[col] == before[col]
            else:
                assert after == before

        # Check /data unguards leading quote only before (optional spaces +) = + - @.
        status, _, data_bytes = _request(port, "GET", "/data")
        assert status == 200
        rows_json = json.loads(data_bytes.decode("utf-8"))["rows"]
        assert rows_json[0]["answer"] == "- First point\n- Second point with `code`"
        assert rows_json[0]["note"] == "  =SUM(1,2)"
        assert rows_json[1]["answer"] == "  =SUM(A1:A2)"
        assert rows_json[2]["answer"] == "'Quoted opening stays quoted"
        assert rows_json[3]["note"] == " - existing guarded note"


def test_clear_grade(tmp_path: Path) -> None:
    sheet = tmp_path / "blind_sheet.csv"
    _write_sheet(sheet, _sample_rows())

    with _running_server(sheet) as port:
        status, _, _ = _post_json(
            port,
            {"question_id": "q1", "label": "A", "grade": "wrong", "note": "check"},
        )
        assert status == 200

        status, _, _ = _post_json(
            port,
            {"question_id": "q1", "label": "A", "grade": "", "note": ""},
        )
        assert status == 200

        _, saved_rows = _read_sheet_raw(sheet)
        assert saved_rows[0]["grade"] == ""
        assert saved_rows[0]["note"] == ""
        assert saved_rows[3]["grade"] == "partly"


def test_refuses_invalid_grade_unknown_row_and_long_note(tmp_path: Path) -> None:
    sheet = tmp_path / "blind_sheet.csv"
    _write_sheet(sheet, _sample_rows())
    before_bytes = sheet.read_bytes()

    with _running_server(sheet) as port:
        for bad_grade in ("good", "CORRECT", "1", None, 42):
            status, _, _ = _post_json(
                port,
                {"question_id": "q1", "label": "A", "grade": bad_grade, "note": ""},
            )
            assert status == 400

        for qid, label in (("q999", "A"), ("q1", "Z")):
            status, _, _ = _post_json(
                port,
                {"question_id": qid, "label": label, "grade": "correct", "note": ""},
            )
            assert status == 404

        status, _, _ = _post_json(
            port,
            {"question_id": "q1", "label": "A", "grade": "correct", "note": "a" * 1001},
        )
        assert status == 400

        assert sheet.read_bytes() == before_bytes

        # Boundary: note of exactly 1000 characters is accepted.
        status, _, _ = _post_json(
            port,
            {"question_id": "q1", "label": "A", "grade": "correct", "note": "a" * 1000},
        )
        assert status == 200


def test_refuses_wrong_host_foreign_origin_wrong_content_type_and_large_body(tmp_path: Path) -> None:
    sheet = tmp_path / "blind_sheet.csv"
    _write_sheet(sheet, _sample_rows())
    before_bytes = sheet.read_bytes()

    with _running_server(sheet) as port:
        valid_payload = {"question_id": "q1", "label": "A", "grade": "correct", "note": ""}

        # Wrong Host on GET and POST
        for bad_host in ("evil.example:8765", f"127.0.0.1:{port + 1}", "localhost"):
            status, _, _ = _request(port, "GET", "/", headers={"Host": bad_host})
            assert status == 403
            status, _, _ = _request(port, "GET", "/data", headers={"Host": bad_host})
            assert status == 403
            status, _, _ = _post_json(port, valid_payload, headers={"Host": bad_host})
            assert status == 403

        # Foreign Origin on POST
        for bad_origin in (
            "http://evil.example",
            "null",
            f"https://127.0.0.1:{port}",
            f"http://127.0.0.1:{port + 1}",
        ):
            status, _, _ = _post_json(port, valid_payload, headers={"Origin": bad_origin})
            assert status == 403

        # Wrong or missing Content-Type on POST
        body = json.dumps(valid_payload).encode("utf-8")
        for bad_ct in ("text/plain", "application/x-www-form-urlencoded"):
            status, _, _ = _request(
                port, "POST", "/grade", body=body, headers={"Content-Type": bad_ct}
            )
            assert status == 415
        status, _, _ = _request(port, "POST", "/grade", body=body, headers={})
        assert status == 415

        # Body over 20 kB
        oversize = b" " * (20 * 1024 + 1)
        status, _, _ = _request(
            port,
            "POST",
            "/grade",
            body=oversize,
            headers={"Content-Type": "application/json"},
        )
        assert status == 413

        assert sheet.read_bytes() == before_bytes

        # Valid localhost Host + matching Origin + charset parameter succeeds
        status, _, _ = _post_json(
            port,
            valid_payload,
            headers={
                "Host": f"localhost:{port}",
                "Origin": f"http://localhost:{port}",
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        assert status == 200


def test_permission_error_returns_409_and_leaves_file_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sheet = tmp_path / "blind_sheet.csv"
    _write_sheet(sheet, _sample_rows())
    before_bytes = sheet.read_bytes()

    def _raise_permission_error(src: Any, dst: Any) -> None:
        raise PermissionError("file open in Excel")

    monkeypatch.setattr(os, "replace", _raise_permission_error)

    with _running_server(sheet) as port:
        status, _, body = _post_json(
            port,
            {"question_id": "q1", "label": "A", "grade": "correct", "note": "locked"},
        )
        assert status == 409
        err = json.loads(body.decode("utf-8"))
        assert err["error"] == "csv_locked"
        assert "Excel" in err["message"]

    assert sheet.read_bytes() == before_bytes
    assert list(tmp_path.glob("*.tmp")) == []


def test_blindness_no_model_names_and_other_paths_404(tmp_path: Path) -> None:
    sheet = tmp_path / "blind_sheet.csv"
    _write_sheet(sheet, _sample_rows())
    (tmp_path / "blind_key.json").write_text(
        json.dumps({"mapping": {"q1": {"A": "secret-model-alpha", "B": "secret-model-beta"}}}),
        encoding="utf-8",
    )
    (tmp_path / "secret-model-alpha.json").write_text(
        json.dumps({"model": "secret-model-alpha", "items": []}),
        encoding="utf-8",
    )

    with _running_server(sheet) as port:
        status, _, html_bytes = _request(port, "GET", "/")
        assert status == 200
        html = html_bytes.decode("utf-8")
        assert "정답 기준 (문서에서 뽑은 핵심)" in html
        assert "참고 문서" not in html
        assert "채점 끝. 이 창을 닫고 Claude에게 '채점 끝'이라고 말하세요." in html
        assert "secret-model-alpha" not in html
        assert "secret-model-beta" not in html
        assert "blind_key" not in html
        assert "innerHTML" not in html
        assert "http://" not in html and "https://" not in html

        status, _, data_bytes = _request(port, "GET", "/data")
        assert status == 200
        data_text = data_bytes.decode("utf-8")
        assert "secret-model-alpha" not in data_text
        assert "secret-model-beta" not in data_text
        assert "blind_key" not in data_text

        for bad_path in (
            "/blind_key.json",
            "/secret-model-alpha.json",
            "/blind_sheet.csv",
            "/../blind_key.json",
            "/favicon.ico",
            "/other",
        ):
            status, _, _ = _request(port, "GET", bad_path)
            assert status == 404

        status, _, _ = _post_json(
            port,
            {"question_id": "q1", "label": "A", "grade": "correct", "note": ""},
            path="/other",
        )
        assert status == 404


def test_html_page_preserves_js_escapes(tmp_path: Path) -> None:
    sheet = tmp_path / "blind_sheet.csv"
    _write_sheet(sheet, _sample_rows())

    with _running_server(sheet) as port:
        status, _, html_bytes = _request(port, "GET", "/")
        assert status == 200
        html = html_bytes.decode("utf-8")
        assert "\x00" not in html
        assert r'split("\n")' in html


def test_llm_compare_reads_saved_grades(tmp_path: Path) -> None:
    from eval import llm_compare

    sheet = tmp_path / llm_compare.BLIND_SHEET_NAME
    key_path = tmp_path / llm_compare.BLIND_KEY_NAME

    rows = _sample_rows()
    for row in rows:
        row["grade"] = ""
        row["note"] = ""
    _write_sheet(sheet, rows)

    key_data = {
        "mapping": {
            "q1": {"A": "model-x", "B": "model-y", "C": "model-z", "D": "model-w"},
            "q2": {"A": "model-y", "B": "model-x", "C": "model-z", "D": "model-w"},
        }
    }
    key_path.write_text(json.dumps(key_data), encoding="utf-8")

    with _running_server(sheet) as port:
        saves = [
            ("q1", "A", "correct", ""),
            ("q1", "B", "partly", "- missing detail"),
            ("q2", "A", "wrong", "=bad"),
            ("q2", "B", "correct", "temp"),
            ("q2", "B", "", ""),
            ("q2", "C", "wrong", ""),
        ]
        for qid, label, grade, note in saves:
            status, _, _ = _post_json(
                port,
                {"question_id": qid, "label": label, "grade": grade, "note": note},
            )
            assert status == 200

    totals, by_type = llm_compare._load_blind_grades(tmp_path)
    assert by_type == {}
    assert totals == {
        "model-x": {"correct": 1, "partly": 0, "wrong": 0, "total": 1},
        "model-y": {"correct": 0, "partly": 1, "wrong": 1, "total": 2},
        "model-z": {"correct": 0, "partly": 0, "wrong": 1, "total": 1},
    }
