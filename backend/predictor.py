"""Defect risk predictor usable both directly in Python and behind FastAPI."""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
import math
import os
from pathlib import Path

import joblib
import pandas as pd
import sklearn

import features
import github_client

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "riskgate_model.joblib"

TRAINED_REPOS = frozenset({
    "apache/activemq",
    "apache/camel",
    "apache/cassandra",
    "apache/flink",
    "apache/groovy",
    "apache/hbase",
    "apache/hive",
    "apache/ignite",
    "apache/kafka",
    "apache/spark",
    "apache/zeppelin",
    "apache/zookeeper",
})

_bundle: dict | None = None
_bundle_path: Path | None = None


def get_model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def load_bundle(path: str | Path | None = None) -> dict:
    """Load and validate the joblib model bundle once per path."""
    global _bundle, _bundle_path
    target = Path(path) if path is not None else get_model_path()
    if _bundle is not None and _bundle_path == target:
        return _bundle

    if not target.exists():
        raise FileNotFoundError(f"Model bundle not found at '{target}'.")

    bundle = joblib.load(target)
    expected_sklearn = bundle.get("sklearn_version")
    installed_sklearn = sklearn.__version__
    if expected_sklearn and installed_sklearn != expected_sklearn:
        raise RuntimeError(
            f"Model bundle requires scikit-learn=={expected_sklearn}, "
            f"but scikit-learn=={installed_sklearn} is installed."
        )

    _bundle = bundle
    _bundle_path = target
    return bundle


def classify_zone(risk_raw: float, thresholds_raw: dict) -> str:
    """Assign risk zone on the raw score where the thresholds were fixed."""
    if risk_raw >= float(thresholds_raw["upper"]):
        return "high"
    if risk_raw < float(thresholds_raw["lower"]):
        return "low"
    return "gray"


def _percentile(value: float, ref: Sequence[float]) -> float:
    """Compute percentile (0..100) using the midpoint of any tied range."""
    n = len(ref)
    scale = 100.0 / (n - 1)
    lo = bisect_left(ref, value)
    hi = bisect_right(ref, value)
    if lo < hi:
        return round(((lo + hi - 1) / 2.0) * scale, 1)
    if lo == 0:
        return 0.0
    if lo == n:
        return 100.0
    frac = (value - float(ref[lo - 1])) / (float(ref[lo]) - float(ref[lo - 1]))
    return round(((lo - 1) + frac) * scale, 1)


def _repo_warnings(repo_full: str, excluded_projects: Sequence[str]) -> list[str]:
    repo_lower = repo_full.lower()
    excluded = {p.lower() for p in excluded_projects}
    if repo_lower in excluded or repo_lower.startswith("apache/hadoop"):
        return [
            f"Repository '{repo_full}' is in the excluded Hadoop project family; "
            "it was excluded from model training."
        ]
    if repo_lower not in TRAINED_REPOS:
        return [
            f"Repository '{repo_full}' is not one of the 12 Apache projects the model "
            "was trained on; predictions may not generalize."
        ]
    return []


def predict_features(feature_values: dict) -> dict:
    """Score a dict of commit features ({la, ld, nf, nd, ns}) without HTTP."""
    bundle = load_bundle()
    feature_names = list(bundle["features"])

    clean: dict[str, float] = {}
    for name in feature_names:
        if name not in feature_values:
            raise ValueError(f"Missing required feature '{name}'.")
        val = feature_values[name]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Feature '{name}' must be a non-negative finite number.")
        fval = float(val)
        if not math.isfinite(fval) or fval < 0:
            raise ValueError(f"Feature '{name}' must be a non-negative finite number.")
        clean[name] = fval

    # Keep exact column order used at fit time.
    X = pd.DataFrame([[clean[name] for name in feature_names]], columns=feature_names)

    model_raw = bundle["model_raw"]
    model_calibrated = bundle["model_calibrated"]
    risk_raw = float(model_raw.predict_proba(X)[0, 1])
    risk_calibrated = float(model_calibrated.predict_proba(X)[0, 1])

    thresholds_raw = {k: float(v) for k, v in bundle["thresholds_raw"].items()}
    thresholds_cal = {k: float(v) for k, v in bundle["thresholds_calibrated"].items()}
    zone = classify_zone(risk_raw, thresholds_raw)

    # Exact log-odds contributions: coef * standardized log1p(x).
    X_log = model_raw.named_steps["log1p"].transform(X)
    X_scaled = model_raw.named_steps["scale"].transform(X_log)[0]
    coefs = model_raw.named_steps["clf"].coef_[0]
    percentile_ref = bundle["percentile_ref"]

    top_factors = []
    for idx, name in enumerate(feature_names):
        val = clean[name]
        contrib = float(coefs[idx] * X_scaled[idx])
        top_factors.append({
            "feature": name,
            "value": val,
            "percentile": _percentile(val, percentile_ref[name]),
            "contribution": contrib,
            "direction": "raises" if contrib >= 0 else "lowers",
        })
    top_factors.sort(key=lambda item: abs(item["contribution"]), reverse=True)

    features_out = dict(clean)
    if "ent" in feature_values and feature_values["ent"] is not None:
        features_out["ent"] = float(feature_values["ent"])

    model_name = str(bundle.get("name") or (_bundle_path.stem if _bundle_path else "riskgate_model"))
    calibration = bundle["calibration"]

    return {
        "commit": None,
        "features": features_out,
        "risk_raw": risk_raw,
        "risk_calibrated": risk_calibrated,
        "zone": zone,
        "thresholds": {
            "raw": thresholds_raw,
            "calibrated": thresholds_cal,
            "zone_basis": "risk_raw",
        },
        "top_factors": top_factors,
        "in_scope": True,
        "scope_reasons": [],
        "warnings": [],
        "model": {
            "name": model_name,
            "train_years": [int(y) for y in bundle["train_years"]],
            "calibration": {
                "method": str(calibration["method"]),
                "years": [int(y) for y in calibration["years"]],
            },
            "features": feature_names,
        },
    }


def predict_commit(owner: str, repo: str, sha: str) -> dict:
    """Fetch a GitHub commit, compute features, check scope, and score risk."""
    bundle = load_bundle()
    commit_data = github_client.fetch_commit(owner, repo, sha)
    files = commit_data["files"]

    computed = features.compute_features(files)
    result = predict_features(computed)

    in_scope, reasons = features.in_training_scope(files)
    scope_reasons = list(reasons)

    if len(commit_data["parents"]) > 1:
        in_scope = False
        scope_reasons.append(
            f"Merge commit ({len(commit_data['parents'])} parents): excluded from training scope."
        )

    if commit_data["files_truncated"]:
        in_scope = False
        scope_reasons.append(
            "GitHub returned a paginated file list (300 files on page 1); "
            "feature counts are partial and commit is out of scope."
        )

    warnings: list[str] = []
    if not in_scope:
        warnings.append(
            "Commit is outside the model's training scope; treat the risk score with caution."
        )
    warnings.extend(
        _repo_warnings(commit_data["commit"]["repo"], bundle.get("excluded_projects", []))
    )

    result["commit"] = commit_data["commit"]
    result["features"] = {k: float(v) for k, v in computed.items()}
    result["in_scope"] = in_scope
    result["scope_reasons"] = scope_reasons
    result["warnings"] = warnings
    return result
