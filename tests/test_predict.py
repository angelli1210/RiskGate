"""Offline tests for the RiskGate prediction service (no network, MongoDB, or API keys)."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import joblib
import pandas as pd
from pydantic import ValidationError
from pymongo.errors import ServerSelectionTimeoutError
import pytest
import requests
import sklearn

import db
import features
import github_client
import main
import predict_api
import predictor

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "features" / "local"
FIXTURE_PATHS = sorted(FIXTURE_DIR.glob("*.json"))


class FakeResponse:
    """Minimal requests.Response stand-in."""

    def __init__(self, status_code: int = 200, payload=None, headers: dict | None = None, bad_json: bool = False):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not valid json")
        return self._payload


class FakeCollection:
    def __init__(self, client: "FakeMongoClient"):
        self._client = client
        self.docs: list[dict] = []

    def insert_one(self, doc: dict):
        self._client.insert_calls += 1
        if self._client.fail:
            raise ServerSelectionTimeoutError("mock mongo unreachable")
        doc["_id"] = f"fake-id-{len(self.docs) + 1}"  # Mimic PyMongo in-place mutation.
        self.docs.append(doc)
        return SimpleNamespace(inserted_id=doc["_id"])


class FakeMongoClient:
    """In-memory MongoClient stand-in so tests never touch a real database."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.insert_calls = 0
        self.collections: dict[str, FakeCollection] = {}
        self.admin = SimpleNamespace(command=self._admin_command)

    def _admin_command(self, name: str):
        if self.fail:
            raise ServerSelectionTimeoutError("mock mongo unreachable")
        return {"ok": 1}

    def __getitem__(self, _db_name: str):
        return self

    def get_collection(self, name: str) -> FakeCollection:
        return self.collections.setdefault(name, FakeCollection(self))


class FakeMongoDatabase:
    def __init__(self, client: FakeMongoClient):
        self._client = client

    def __getitem__(self, collection_name: str) -> FakeCollection:
        return self._client.get_collection(collection_name)


# Wire FakeMongoClient[db_name][collection_name] cleanly.
FakeMongoClient.__getitem__ = lambda self, _db_name: FakeMongoDatabase(self)


def _split_repo(repo_field: str) -> tuple[str, str]:
    if "/" in repo_field:
        owner, repo = repo_field.split("/", 1)
        return owner, repo
    return "apache", repo_field


def _fixture_to_github_payload(fixture: dict) -> tuple[str, dict]:
    owner, repo = _split_repo(fixture["repo"])
    sha = fixture["commit_id"]
    author_iso = datetime.fromtimestamp(int(fixture["author_time"]), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    url = f"https://github.com/{owner}/{repo}/commit/{sha}"
    payload = {
        "sha": sha,
        "html_url": url,
        "commit": {
            "message": fixture["subject"],
            "author": {"date": author_iso},
        },
        "parents": [{"sha": p} for p in fixture["parents"]],
        "files": [features._numstat_to_api(entry) for entry in fixture["files_renames"]],
    }
    return url, payload


def _make_commit_payload(
    owner: str = "apache",
    repo: str = "kafka",
    sha: str = "a" * 40,
    files: list[dict] | None = None,
    parents: list[dict] | None = None,
) -> dict:
    if files is None:
        files = [
            {
                "filename": "core/src/main/java/org/apache/kafka/Foo.java",
                "additions": 12,
                "deletions": 3,
                "changes": 15,
                "status": "modified",
            }
        ]
    if parents is None:
        parents = [{"sha": "b" * 40}]
    return {
        "sha": sha,
        "html_url": f"https://github.com/{owner}/{repo}/commit/{sha}",
        "commit": {
            "message": "Test commit",
            "author": {"date": "2016-03-07T23:41:06Z"},
        },
        "parents": parents,
        "files": files,
    }


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    """Reset caches, skip retry sleeps, and swap MongoDB for an in-memory fake."""
    github_client.clear_cache()
    db.reset()
    fake_mongo = FakeMongoClient()
    monkeypatch.setattr(db, "_get_client", lambda: fake_mongo)
    monkeypatch.setattr(github_client, "_sleep", lambda _seconds: None)
    yield fake_mongo
    github_client.clear_cache()
    db.reset()


@pytest.fixture
def client():
    with TestClient(main.app) as c:
        yield c


def test_fixture_count():
    assert len(FIXTURE_PATHS) == 20


@pytest.mark.parametrize("fixture_path", FIXTURE_PATHS, ids=lambda p: p.stem)
def test_real_commit_fixtures_match_csv_model_and_log_odds(fixture_path: Path, client, monkeypatch):
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    url, gh_payload = _fixture_to_github_payload(fixture)
    csv_vals = fixture["csv"]

    monkeypatch.setattr(
        github_client,
        "_http_get",
        lambda _url, headers, timeout: FakeResponse(200, gh_payload),
    )

    resp_link = client.post("/predict", json={"commit_url": url})
    assert resp_link.status_code == 200, resp_link.text
    by_link = resp_link.json()

    # 1. Computed features equal the dataset CSV values.
    for key in ("la", "ld", "nf", "nd", "ns"):
        assert by_link["features"][key] == csv_vals[key]
    assert by_link["features"]["ent"] == pytest.approx(csv_vals["ent"], rel=1e-4, abs=1e-4)

    # 2. /predict by link and by features give identical risk and zone.
    feat_payload = {key: csv_vals[key] for key in ("la", "ld", "nf", "nd", "ns")}
    resp_feat = client.post("/predict", json={"features": feat_payload})
    assert resp_feat.status_code == 200, resp_feat.text
    by_feat = resp_feat.json()

    assert by_link["risk_raw"] == pytest.approx(by_feat["risk_raw"], abs=1e-12)
    assert by_link["risk_calibrated"] == pytest.approx(by_feat["risk_calibrated"], abs=1e-12)
    assert by_link["zone"] == by_feat["zone"]

    # 3. Risk equals model_raw.predict_proba on the CSV values.
    bundle = predictor.load_bundle()
    feat_order = list(bundle["features"])
    X = pd.DataFrame([[csv_vals[f] for f in feat_order]], columns=feat_order)
    expected_raw = float(bundle["model_raw"].predict_proba(X)[0, 1])
    expected_cal = float(bundle["model_calibrated"].predict_proba(X)[0, 1])
    assert by_link["risk_raw"] == pytest.approx(expected_raw, abs=1e-12)
    assert by_link["risk_calibrated"] == pytest.approx(expected_cal, abs=1e-12)

    # 4. Contributions plus intercept reproduce the log-odds.
    factors = by_link["top_factors"]
    assert len(factors) == 5
    assert {f["feature"] for f in factors} == set(feat_order)
    abs_contribs = [abs(f["contribution"]) for f in factors]
    assert abs_contribs == sorted(abs_contribs, reverse=True)
    for item in factors:
        assert 0.0 <= item["percentile"] <= 100.0
        assert item["direction"] == ("raises" if item["contribution"] >= 0 else "lowers")

    intercept = float(bundle["model_raw"].named_steps["clf"].intercept_[0])
    log_odds = intercept + sum(item["contribution"] for item in factors)
    assert 1.0 / (1.0 + math.exp(-log_odds)) == pytest.approx(by_link["risk_raw"], abs=1e-10)


def test_zone_boundaries(client, monkeypatch):
    bundle = predictor.load_bundle()
    t_raw = bundle["thresholds_raw"]
    upper = float(t_raw["upper"])
    lower = float(t_raw["lower"])

    assert predictor.classify_zone(upper, t_raw) == "high"
    assert predictor.classify_zone(upper - 1e-12, t_raw) == "gray"
    assert predictor.classify_zone(lower, t_raw) == "gray"
    assert predictor.classify_zone(lower - 1e-12, t_raw) == "low"

    # End-to-end check on /predict by placing thresholds right around a real score.
    sample = {"la": 20, "ld": 5, "nf": 2, "nd": 1, "ns": 1}
    base = predictor.predict_features(sample)
    score = base["risk_raw"]

    cases = [
        (score, score - 0.1, "high"),        # exactly at upper
        (score + 1e-9, score - 0.1, "gray"), # just below upper
        (score + 0.1, score, "gray"),        # exactly at lower
        (score + 0.1, score + 1e-9, "low"),  # just below lower
    ]
    for u, l, expected_zone in cases:
        patched = dict(bundle)
        patched["thresholds_raw"] = {**t_raw, "upper": u, "lower": l}
        monkeypatch.setattr(predictor, "_bundle", patched)
        resp = client.post("/predict", json={"features": sample})
        assert resp.status_code == 200
        assert resp.json()["zone"] == expected_zone


def test_percentile_midpoint_for_ties():
    # Indices 0..79 tied at 1, indices 80..99 tied at 2, index 100 is 10.
    ref = [1.0] * 80 + [2.0] * 20 + [10.0]
    assert predictor._percentile(1.0, ref) == 39.5
    assert predictor._percentile(2.0, ref) == 89.5
    assert predictor._percentile(10.0, ref) == 100.0
    assert predictor._percentile(0.0, ref) == 0.0
    assert predictor._percentile(50.0, ref) == 100.0
    assert predictor._percentile(6.0, ref) == 99.5


@pytest.mark.parametrize(
    "body",
    [
        {},
        {
            "commit_url": "https://github.com/apache/kafka/commit/a1b2c3d",
            "features": {"la": 1, "ld": 1, "nf": 1, "nd": 1, "ns": 1},
        },
        {"commit_url": "http://github.com/apache/kafka/commit/a1b2c3d"},
        {"commit_url": "https://evil.com/apache/kafka/commit/a1b2c3d"},
        {"commit_url": "https://github.com.evil.com/apache/kafka/commit/a1b2c3d"},
        {"commit_url": "https://user:pass@github.com/apache/kafka/commit/a1b2c3d"},
        {"commit_url": "https://github.com:443/apache/kafka/commit/a1b2c3d"},
        {"commit_url": "https://api.github.com/repos/apache/kafka/commits/a1b2c3d"},
        {"commit_url": "https://github.com/apache/../commit/a1b2c3d"},
        {"commit_url": "https://github.com/apache/kafka/commit/../../etc/passwd"},
        {"commit_url": "https://github.com/apache/kafka/commit/nothex!"},
        {"commit_url": "https://github.com/apache/kafka/commit/abc12"},
        {"commit_url": "https://github.com/apache/kafka/commit/" + "a" * 41},
        {"commit_url": "https://github.com/-bad/kafka/commit/a1b2c3d"},
        {"commit_url": "https://github.com/apache/kafka/pull/123"},
        {"commit_url": "https://github.com/apache/kafka/commit/a1b2c3d?x=1"},
        {"commit_url": "https://github.com/apache/kafka/commit/a1b2c3d\n"},
        {"commit_url": "file:///etc/passwd"},
        {"features": {"la": -1, "ld": 0, "nf": 1, "nd": 1, "ns": 1}},
        {"features": {"la": True, "ld": 0, "nf": 1, "nd": 1, "ns": 1}},
        {"features": {"la": "10", "ld": 0, "nf": 1, "nd": 1, "ns": 1}},
        {"features": {"la": 1, "ld": 0, "nf": 1, "nd": 1, "ns": 1, "extra": 2}},
    ],
)
def test_invalid_and_hostile_inputs_give_422_and_no_http_call(body, client, monkeypatch):
    calls = 0

    def fail_if_called(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("HTTP GET should not be called for invalid input")

    monkeypatch.setattr(github_client, "_http_get", fail_if_called)
    resp = client.post("/predict", json=body)
    assert resp.status_code == 422
    assert calls == 0


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_features_rejected(bad_val):
    with pytest.raises(ValidationError):
        predict_api.FeaturesInput(la=bad_val, ld=0, nf=1, nd=1, ns=1)


def test_github_404_returns_404(client, monkeypatch):
    monkeypatch.setattr(
        github_client,
        "_http_get",
        lambda _url, headers, timeout: FakeResponse(404, {"message": "Not Found"}),
    )
    resp = client.post(
        "/predict",
        json={"commit_url": "https://github.com/apache/kafka/commit/1234567"},
    )
    assert resp.status_code == 404


@pytest.mark.parametrize(
    "fake_resp",
    [
        FakeResponse(
            403,
            {"message": "API rate limit exceeded"},
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1800000000"},
        ),
        FakeResponse(429, {"message": "Too Many Requests"}, headers={"Retry-After": "60"}),
    ],
)
def test_github_rate_limit_returns_503_without_leaking_token(fake_resp, client, monkeypatch):
    secret = "ghp_secret_token_never_leak"
    monkeypatch.setenv("GITHUB_TOKEN", secret)
    monkeypatch.setattr(github_client, "_http_get", lambda _url, headers, timeout: fake_resp)

    resp = client.post(
        "/predict",
        json={"commit_url": "https://github.com/apache/kafka/commit/1234567"},
    )
    assert resp.status_code == 503
    assert "rate limit" in resp.json()["detail"].lower()
    assert secret not in resp.text
    assert "Traceback" not in resp.text


def test_github_upstream_errors_return_502_without_leaking_token(client, monkeypatch):
    secret = "ghp_secret_token_never_leak"
    monkeypatch.setenv("GITHUB_TOKEN", secret)

    def raise_conn_err(_url, headers, timeout):
        raise requests.ConnectionError("network down")

    for fake_get in [
        lambda _u, headers, timeout: FakeResponse(500, {"message": "oops"}),
        lambda _u, headers, timeout: FakeResponse(200, bad_json=True),
        raise_conn_err,
    ]:
        github_client.clear_cache()
        monkeypatch.setattr(github_client, "_http_get", fake_get)
        resp = client.post(
            "/predict",
            json={"commit_url": "https://github.com/apache/kafka/commit/1234567"},
        )
        assert resp.status_code == 502
        assert secret not in resp.text
        assert "Traceback" not in resp.text


@pytest.mark.parametrize(
    "first_failure",
    [
        requests.ConnectionError("transient connection reset"),
        requests.ReadTimeout("transient read timeout"),
        FakeResponse(500, {"message": "internal error"}),
        FakeResponse(502, {"message": "bad gateway"}),
        FakeResponse(503, {"message": "service unavailable"}),
        FakeResponse(504, {"message": "gateway timeout"}),
    ],
    ids=["connection_error", "read_timeout", "http_500", "http_502", "http_503", "http_504"],
)
def test_github_retry_succeeds_after_one_failure(first_failure, client, monkeypatch):
    calls = 0
    sleeps: list[float] = []
    timeouts: list[object] = []
    payload = _make_commit_payload()

    def fake_get(_url, headers, timeout):
        nonlocal calls
        calls += 1
        timeouts.append(timeout)
        if calls == 1:
            if isinstance(first_failure, Exception):
                raise first_failure
            return first_failure
        return FakeResponse(200, payload)

    monkeypatch.setattr(github_client, "_http_get", fake_get)
    monkeypatch.setattr(github_client, "_sleep", sleeps.append)

    resp = client.post(
        "/predict",
        json={"commit_url": f"https://github.com/apache/kafka/commit/{'a' * 40}"},
    )
    assert resp.status_code == 200, resp.text
    assert calls == 2
    assert sleeps == [0.5]
    assert timeouts == [github_client.REQUEST_TIMEOUT, github_client.REQUEST_TIMEOUT]


@pytest.mark.parametrize(
    ("failure", "expected_detail"),
    [
        (requests.ConnectionError("network down"), "Could not reach GitHub API."),
        (requests.ReadTimeout("read timed out"), "Could not reach GitHub API."),
        (FakeResponse(500, {"message": "oops"}), "GitHub API returned HTTP 500."),
        (FakeResponse(502, {"message": "bad gateway"}), "GitHub API returned HTTP 502."),
        (FakeResponse(503, {"message": "unavailable"}), "GitHub API returned HTTP 503."),
        (FakeResponse(504, {"message": "timeout"}), "GitHub API returned HTTP 504."),
    ],
    ids=["connection_error", "read_timeout", "http_500", "http_502", "http_503", "http_504"],
)
def test_github_retry_exhausted_returns_502(failure, expected_detail, client, monkeypatch):
    calls = 0
    sleeps: list[float] = []

    def fake_get(_url, headers, timeout):
        nonlocal calls
        calls += 1
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(github_client, "_http_get", fake_get)
    monkeypatch.setattr(github_client, "_sleep", sleeps.append)

    resp = client.post(
        "/predict",
        json={"commit_url": "https://github.com/apache/kafka/commit/1234567"},
    )
    assert resp.status_code == 502
    assert expected_detail in resp.json()["detail"]
    assert calls == 3
    assert sleeps == [0.5, 1.5]


@pytest.mark.parametrize(
    ("fake_resp", "expected_status"),
    [
        (FakeResponse(404, {"message": "Not Found"}), 404),
        (
            FakeResponse(
                403,
                {"message": "API rate limit exceeded"},
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1800000000"},
            ),
            503,
        ),
        (
            FakeResponse(429, {"message": "Too Many Requests"}, headers={"Retry-After": "60"}),
            503,
        ),
        (FakeResponse(403, {"message": "Forbidden"}), 502),
        (FakeResponse(422, {"message": "Validation Failed"}), 502),
    ],
    ids=["404", "403_rate_limit", "429_rate_limit", "403_forbidden", "422"],
)
def test_github_no_retry_on_client_or_rate_limit_errors(fake_resp, expected_status, client, monkeypatch):
    calls = 0
    sleeps: list[float] = []

    def fake_get(_url, headers, timeout):
        nonlocal calls
        calls += 1
        return fake_resp

    monkeypatch.setattr(github_client, "_http_get", fake_get)
    monkeypatch.setattr(github_client, "_sleep", sleeps.append)

    resp = client.post(
        "/predict",
        json={"commit_url": "https://github.com/apache/kafka/commit/1234567"},
    )
    assert resp.status_code == expected_status
    assert calls == 1
    assert sleeps == []


def test_github_timeout_pair_keeps_worst_case_below_20s():
    assert isinstance(github_client.REQUEST_TIMEOUT, tuple)
    connect_timeout, read_timeout = github_client.REQUEST_TIMEOUT
    assert connect_timeout > 0 and read_timeout > 0
    max_attempts = len(github_client.RETRY_DELAYS) + 1
    worst_case_seconds = max_attempts * (connect_timeout + read_timeout) + sum(github_client.RETRY_DELAYS)
    assert worst_case_seconds < 20.0


def test_merge_commit_is_out_of_scope(client, monkeypatch):
    payload = _make_commit_payload(parents=[{"sha": "1" * 40}, {"sha": "2" * 40}])
    monkeypatch.setattr(
        github_client,
        "_http_get",
        lambda _url, headers, timeout: FakeResponse(200, payload),
    )
    resp = client.post(
        "/predict",
        json={"commit_url": f"https://github.com/apache/kafka/commit/{'a' * 40}"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["in_scope"] is False
    assert any("merge" in reason.lower() for reason in data["scope_reasons"])
    assert any("scope" in w.lower() for w in data["warnings"])


def test_no_java_commit_is_out_of_scope(client, monkeypatch):
    payload = _make_commit_payload(
        files=[
            {
                "filename": "README.md",
                "additions": 10,
                "deletions": 2,
                "changes": 12,
                "status": "modified",
            }
        ]
    )
    monkeypatch.setattr(
        github_client,
        "_http_get",
        lambda _url, headers, timeout: FakeResponse(200, payload),
    )
    resp = client.post(
        "/predict",
        json={"commit_url": f"https://github.com/apache/kafka/commit/{'a' * 40}"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["in_scope"] is False
    assert len(data["scope_reasons"]) >= 1
    assert any("scope" in w.lower() for w in data["warnings"])


def test_paginated_files_marked_partial_without_paging(client, monkeypatch):
    calls = 0
    many_files = [
        {
            "filename": f"core/src/main/java/org/apache/kafka/File{i}.java",
            "additions": 1,
            "deletions": 0,
            "changes": 1,
            "status": "modified",
        }
        for i in range(300)
    ]
    payload = _make_commit_payload(files=many_files)

    def fake_get(_url, headers, timeout):
        nonlocal calls
        calls += 1
        return FakeResponse(
            200,
            payload,
            headers={"Link": '<https://api.github.com/next>; rel="next"'},
        )

    monkeypatch.setattr(github_client, "_http_get", fake_get)
    resp = client.post(
        "/predict",
        json={"commit_url": f"https://github.com/apache/kafka/commit/{'a' * 40}"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert calls == 1
    assert data["in_scope"] is False
    assert any("partial" in reason.lower() for reason in data["scope_reasons"])


def test_repo_warnings_and_commit_cache(client, monkeypatch):
    calls = 0

    def fake_get(url, headers, timeout):
        nonlocal calls
        calls += 1
        parts = url.split("/")
        owner, repo, sha = parts[4], parts[5], parts[7]
        return FakeResponse(200, _make_commit_payload(owner=owner, repo=repo, sha=sha))

    monkeypatch.setattr(github_client, "_http_get", fake_get)

    # Trained Apache project in scope: no warnings, second call hits cache.
    kafka_url = f"https://github.com/apache/kafka/commit/{'a' * 40}"
    r1 = client.post("/predict", json={"commit_url": kafka_url})
    r2 = client.post("/predict", json={"commit_url": kafka_url})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["warnings"] == []
    assert calls == 1

    # Excluded Hadoop family.
    r_hadoop = client.post(
        "/predict",
        json={"commit_url": f"https://github.com/apache/hadoop-common/commit/{'b' * 40}"},
    )
    assert r_hadoop.status_code == 200
    assert any("excluded" in w.lower() or "hadoop" in w.lower() for w in r_hadoop.json()["warnings"])

    # External (untrained) repository.
    r_ext = client.post(
        "/predict",
        json={"commit_url": f"https://github.com/octocat/hello-world/commit/{'c' * 40}"},
    )
    assert r_ext.status_code == 200
    assert any("trained" in w.lower() for w in r_ext.json()["warnings"])


def test_mongo_down_still_answers_with_cooldown_and_health(isolated_env, client):
    isolated_env.fail = True
    payload = {"features": {"la": 10, "ld": 2, "nf": 1, "nd": 1, "ns": 1}}

    r1 = client.post("/predict", json=payload)
    r2 = client.post("/predict", json=payload)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["prediction_id"] is None
    assert r2.json()["prediction_id"] is None
    assert isolated_env.insert_calls == 1  # Cool-down skipped second Mongo attempt.

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "mongo": "error: ServerSelectionTimeoutError",
        "model": "ok",
    }


def test_health_ok_and_db_save_does_not_mutate_caller_dict(isolated_env, client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "mongo": "ok", "model": "ok"}

    doc = {"request": {"la": 5}, "nested": {"k": "v"}}
    inserted_id = db.save("predictions", doc)
    assert inserted_id == "fake-id-1"
    assert "_id" not in doc


def test_sklearn_version_mismatch_fails_clearly(tmp_path, monkeypatch):
    dummy_model = tmp_path / "bad_model.joblib"
    dummy_model.write_bytes(b"placeholder")
    monkeypatch.setattr(joblib, "load", lambda _p: {"sklearn_version": "0.0.0"})

    with pytest.raises(RuntimeError) as exc_info:
        predictor.load_bundle(path=dummy_model)
    msg = str(exc_info.value)
    assert "0.0.0" in msg and sklearn.__version__ in msg
