"""FastAPI router for POST /predict."""

from datetime import datetime, timezone
import math
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import db
import github_client
import predictor

router = APIRouter()


class FeaturesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    la: float = Field(..., ge=0, allow_inf_nan=False, description="Lines added")
    ld: float = Field(..., ge=0, allow_inf_nan=False, description="Lines deleted")
    nf: float = Field(..., ge=0, allow_inf_nan=False, description="Files modified")
    nd: float = Field(..., ge=0, allow_inf_nan=False, description="Directories modified")
    ns: float = Field(..., ge=0, allow_inf_nan=False, description="Subsystems modified")

    @field_validator("la", "ld", "nf", "nd", "ns", mode="before")
    @classmethod
    def check_number(cls, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Feature must be a non-negative finite number.")
        fval = float(value)
        if not math.isfinite(fval) or fval < 0:
            raise ValueError("Feature must be a non-negative finite number.")
        return fval


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "commit_url": "https://github.com/apache/kafka/commit/a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
                },
                {
                    "features": {"la": 120, "ld": 35, "nf": 6, "nd": 3, "ns": 2}
                },
            ]
        },
    )

    commit_url: str | None = Field(
        default=None,
        description="GitHub commit URL: https://github.com/{owner}/{repo}/commit/{sha}",
    )
    features: FeaturesInput | None = Field(
        default=None,
        description="Direct commit metric values instead of commit_url",
    )

    @field_validator("commit_url")
    @classmethod
    def check_commit_url(cls, value: str | None) -> str | None:
        if value is not None:
            github_client.parse_commit_url(value)
        return value

    @model_validator(mode="after")
    def check_exactly_one_input(self) -> "PredictRequest":
        has_url = self.commit_url is not None
        has_features = self.features is not None
        if has_url == has_features:
            raise ValueError("Provide exactly one of 'commit_url' or 'features'.")
        return self


class CommitInfo(BaseModel):
    repo: str
    sha: str
    message: str
    author_date: str | None = None
    html_url: str


class FeaturesOut(BaseModel):
    la: float
    ld: float
    nf: float
    nd: float
    ns: float
    ent: float | None = None


class ThresholdsOut(BaseModel):
    raw: dict[str, float]
    calibrated: dict[str, float]
    zone_basis: str = "risk_raw"


class FactorContribution(BaseModel):
    feature: str
    value: float
    percentile: float
    contribution: float
    direction: Literal["raises", "lowers"]


class CalibrationInfo(BaseModel):
    method: str
    years: list[int]


class ModelInfo(BaseModel):
    name: str
    train_years: list[int]
    calibration: CalibrationInfo
    features: list[str]


class PredictResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "prediction_id": "67c1f8a2b3d4e5f60718293a",
                    "commit": {
                        "repo": "apache/kafka",
                        "sha": "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
                        "message": "KAFKA-1234: Fix log segment roll race condition",
                        "author_date": "2016-03-07T23:41:06Z",
                        "html_url": "https://github.com/apache/kafka/commit/a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
                    },
                    "features": {"la": 120.0, "ld": 35.0, "nf": 6.0, "nd": 3.0, "ns": 2.0, "ent": 0.72},
                    "risk_raw": 0.74,
                    "risk_calibrated": 0.48,
                    "zone": "gray",
                    "thresholds": {
                        "raw": {
                            "upper": 0.8267560165754747,
                            "lower": 0.463290110541807,
                            "top_share": 0.1,
                            "recall_target": 0.8,
                        },
                        "calibrated": {"upper": 0.7022, "lower": 0.2602},
                        "zone_basis": "risk_raw",
                    },
                    "top_factors": [
                        {
                            "feature": "la",
                            "value": 120.0,
                            "percentile": 84.0,
                            "contribution": 0.62,
                            "direction": "raises",
                        }
                    ],
                    "in_scope": True,
                    "scope_reasons": [],
                    "warnings": [],
                    "model": {
                        "name": "riskgate_model",
                        "train_years": [2010, 2014],
                        "calibration": {"method": "sigmoid", "years": [2015, 2016]},
                        "features": ["la", "ld", "nf", "nd", "ns"],
                    },
                }
            ]
        }
    )

    prediction_id: str | None
    commit: CommitInfo | None
    features: FeaturesOut
    risk_raw: float
    risk_calibrated: float
    zone: Literal["high", "gray", "low"]
    thresholds: ThresholdsOut
    top_factors: list[FactorContribution]
    in_scope: bool
    scope_reasons: list[str]
    warnings: list[str]
    model: ModelInfo


@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict commit defect risk",
    responses={
        404: {"description": "Commit not found on GitHub"},
        502: {"description": "GitHub API error or invalid upstream response"},
        503: {"description": "GitHub API rate limit exceeded"},
    },
)
def predict(body: PredictRequest) -> PredictResponse:
    if body.commit_url is not None:
        owner, repo, sha = github_client.parse_commit_url(body.commit_url)
        try:
            result = predictor.predict_commit(owner, repo, sha)
        except github_client.CommitNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except github_client.GitHubRateLimitError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except github_client.GitHubUpstreamError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
    else:
        assert body.features is not None
        result = predictor.predict_features(body.features.model_dump())

    record = {
        "request": body.model_dump(exclude_none=True),
        "response": result,
        "created_at": datetime.now(timezone.utc),
    }
    prediction_id = db.save("predictions", record)
    return PredictResponse(prediction_id=prediction_id, **result)
