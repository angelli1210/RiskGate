"""Best-effort MongoDB helper with short timeouts and failure cool-down."""

import copy
import logging
import os
import time

from pymongo import MongoClient

logger = logging.getLogger(__name__)

TIMEOUT_MS = int(os.environ.get("MONGODB_TIMEOUT_MS", "1000"))
COOLDOWN_SECONDS = float(os.environ.get("MONGODB_COOLDOWN_SECONDS", "30"))
DB_NAME = os.environ.get("MONGODB_DB", "riskgate")

_client: MongoClient | None = None
_down_until: float = 0.0


def _get_client() -> MongoClient:
    """Create the MongoClient lazily so tests and imports never block."""
    global _client
    if _client is None:
        uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017")
        _client = MongoClient(
            uri,
            serverSelectionTimeoutMS=TIMEOUT_MS,
            connectTimeoutMS=TIMEOUT_MS,
            socketTimeoutMS=max(TIMEOUT_MS, 2000),
        )
    return _client


def reset() -> None:
    """Reset cached client and cool-down state (useful in tests)."""
    global _client, _down_until
    _client = None
    _down_until = 0.0


def save(collection: str, doc: dict) -> str | None:
    """Insert a copy of doc; return inserted id as str, or None if Mongo is down."""
    global _down_until
    if time.monotonic() < _down_until:
        return None
    try:
        payload = copy.deepcopy(doc)  # PyMongo adds _id in-place; protect caller's dict.
        result = _get_client()[DB_NAME][collection].insert_one(payload)
        _down_until = 0.0
        return str(result.inserted_id)
    except Exception as exc:
        _down_until = time.monotonic() + COOLDOWN_SECONDS
        logger.warning(
            "MongoDB save to '%s' failed (%s); skipping writes for %.0fs",
            collection,
            type(exc).__name__,
            COOLDOWN_SECONDS,
        )
        return None


def ping() -> str:
    """Return 'ok' if MongoDB responds, else 'error: <ExceptionType>'."""
    global _down_until
    try:
        _get_client().admin.command("ping")
        _down_until = 0.0
        return "ok"
    except Exception as exc:
        _down_until = time.monotonic() + COOLDOWN_SECONDS
        return f"error: {type(exc).__name__}"
