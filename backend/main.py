import os

from fastapi import FastAPI
from pymongo import MongoClient

app = FastAPI(title="RiskGate API")
mongo = MongoClient(os.environ.get("MONGODB_URI", "mongodb://localhost:27017"), serverSelectionTimeoutMS=2000)


@app.get("/health")
def health():
    try:
        mongo.admin.command("ping")
        db = "ok"
    except Exception as e:  # report, don't crash: health must answer even when Mongo is down
        db = f"error: {type(e).__name__}"
    return {"status": "ok", "mongo": db}
