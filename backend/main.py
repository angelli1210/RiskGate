"""RiskGate FastAPI entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

import agent_api
import ask_api
import db
import predict_api
import predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    predictor.load_bundle()  # Fail fast on missing model or sklearn mismatch.
    yield


app = FastAPI(title="RiskGate API", lifespan=lifespan)
app.include_router(predict_api.router)
app.include_router(ask_api.router)
app.include_router(agent_api.router)


@app.get("/health")
def health():
    try:
        predictor.load_bundle()
        model_status = "ok"
    except Exception as exc:  # report, don't crash: health must answer
        model_status = f"error: {type(exc).__name__}"
    return {"status": "ok", "mongo": db.ping(), "model": model_status}
