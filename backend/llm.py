"""Hosted chat model factory using LangChain's init_chat_model."""

from __future__ import annotations

import importlib
import logging
import os

logger = logging.getLogger(__name__)

# All three provider integrations are pinned in backend/requirements-rag.txt.
PROVIDERS: dict[str, tuple[str, str, str]] = {
    "gemini": ("google_genai", "GOOGLE_API_KEY", "langchain_google_genai"),
    "openai": ("openai", "OPENAI_API_KEY", "langchain_openai"),
    "anthropic": ("anthropic", "ANTHROPIC_API_KEY", "langchain_anthropic"),
}

LLM_TIMEOUT_SECONDS = 30.0
LLM_MAX_RETRIES = 2


def get_chat_model(rate_limiter=None):
    """Return a configured LangChain chat model, or None if unconfigured."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    model_name = os.getenv("LLM_MODEL", "").strip()

    if not model_name:
        return None
    if provider not in PROVIDERS:
        logger.warning("Unsupported LLM_PROVIDER=%r; expected one of %s", provider, list(PROVIDERS))
        return None

    lc_provider, key_env, package_name = PROVIDERS[provider]
    if not os.getenv(key_env, "").strip():
        return None

    # Import provider integration and LangChain lazily so unused providers are not imported at startup.
    try:
        importlib.import_module(package_name)
        from langchain.chat_models import init_chat_model
    except ImportError:
        logger.warning("Package %r is required for LLM_PROVIDER=%r", package_name, provider)
        return None

    kwargs = {
        "model": model_name,
        "model_provider": lc_provider,
        "timeout": LLM_TIMEOUT_SECONDS,
        "max_retries": LLM_MAX_RETRIES,
    }
    if rate_limiter is not None:
        kwargs["rate_limiter"] = rate_limiter
    return init_chat_model(**kwargs)
