"""FastAPI router for retrieval-augmented question answering."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

import db
import rag

router = APIRouter(tags=["qa"])


class AskRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "question": "Why should I split a large change into smaller pull requests?",
                "k": 4,
            }
        },
    )

    question: str = Field(..., min_length=3, max_length=1000, description="Code-review question to answer.")
    k: int = Field(default=4, ge=1, le=8, description="Number of passages to retrieve.")


class PassageOut(BaseModel):
    id: str
    text: str
    source: str
    title: str
    heading: str
    path: str
    url: str
    license: str
    score: float


class CitationOut(BaseModel):
    index: int
    id: str
    source: str
    title: str
    heading: str
    path: str
    url: str
    license: str
    score: float


class AskResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "ask_id": "665f1a2b3c4d5e6f7a8b9c0d",
                "question": "Why should I split a large change into smaller pull requests?",
                "answer": "Smaller CLs are reviewed more quickly, reviewed more thoroughly, and are less likely to introduce bugs [1].",
                "mode": "answered",
                "grounded": True,
                "citations": [
                    {
                        "index": 1,
                        "id": "small:eng-practices/review/developer/small-cls.md:0001",
                        "source": "eng-practices",
                        "title": "Small CLs",
                        "heading": "Small CLs > Why Write Small CLs?",
                        "path": "eng-practices/review/developer/small-cls.md",
                        "url": "https://github.com/google/eng-practices/blob/master/review/developer/small-cls.md",
                        "license": "CC-BY 3.0",
                        "score": 0.7214,
                    }
                ],
                "passages": [
                    {
                        "id": "small:eng-practices/review/developer/small-cls.md:0001",
                        "text": "Small CLs > Why Write Small CLs?\n\nSmall CLs are reviewed more quickly and more thoroughly...",
                        "source": "eng-practices",
                        "title": "Small CLs",
                        "heading": "Small CLs > Why Write Small CLs?",
                        "path": "eng-practices/review/developer/small-cls.md",
                        "url": "https://github.com/google/eng-practices/blob/master/review/developer/small-cls.md",
                        "license": "CC-BY 3.0",
                        "score": 0.7214,
                    }
                ],
            }
        }
    )

    ask_id: str | None
    question: str
    answer: str
    mode: str
    grounded: bool
    citations: list[CitationOut]
    passages: list[PassageOut]


@router.post("/ask", response_model=AskResponse, summary="Answer a code-review question using RAG")
def ask_question(payload: AskRequest) -> AskResponse:
    result = rag.answer(payload.question, k=payload.k)
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "k": payload.k,
        **result,
    }
    ask_id = db.save("questions", record)
    return AskResponse(ask_id=ask_id, **result)
