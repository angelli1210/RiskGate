"""Strict GitHub commit URL validation and REST API client with small cache."""

from collections import OrderedDict
import copy
from datetime import datetime, timezone
import logging
import os
import re
import time

import requests

logger = logging.getLogger(__name__)

# Worst-case wait across 3 attempts (initial + 2 retries) with 0.5 s + 1.5 s backoff:
# 3 * (1.5 s connect + 3.0 s read) + 2.0 s = 15.5 s, well below the 20 s agent limit
# for /predict (leaving headroom for scoring, DB writes, and response overhead).
CONNECT_TIMEOUT = float(os.environ.get("GITHUB_CONNECT_TIMEOUT_SECONDS", "1.5"))
READ_TIMEOUT = float(os.environ.get("GITHUB_READ_TIMEOUT_SECONDS", "3.0"))
REQUEST_TIMEOUT: tuple[float, float] = (CONNECT_TIMEOUT, READ_TIMEOUT)
RETRY_DELAYS: tuple[float, ...] = (0.5, 1.5)
_RETRYABLE_STATUS_CODES = frozenset({500, 502, 503, 504})
_RETRYABLE_EXCEPTIONS = (requests.ConnectionError, requests.Timeout)
CACHE_MAX_SIZE = 128
CACHE_TTL_SECONDS = 1800

_OWNER_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?\Z")
_REPO_RE = re.compile(r"\A[A-Za-z0-9._-]{1,100}\Z")
_SHA_RE = re.compile(r"\A[0-9a-fA-F]{7,40}\Z")
_COMMIT_URL_RE = re.compile(
    r"\Ahttps://github\.com/"
    r"(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)/"
    r"(?P<repo>[A-Za-z0-9._-]{1,100})/"
    r"commit/"
    r"(?P<sha>[0-9a-fA-F]{7,40})/?\Z"
)

_cache: OrderedDict[tuple[str, str, str], tuple[float, dict]] = OrderedDict()


class GitHubError(Exception):
    """Base error for GitHub API failures."""


class CommitNotFoundError(GitHubError):
    """Commit or repository does not exist on GitHub."""


class GitHubRateLimitError(GitHubError):
    """GitHub API rate limit has been exhausted."""


class GitHubUpstreamError(GitHubError):
    """GitHub API network failure, bad status, or malformed payload."""


def clear_cache() -> None:
    """Clear the in-memory commit cache."""
    _cache.clear()


def validate_commit_parts(owner: str, repo: str, sha: str) -> tuple[str, str, str]:
    """Validate owner, repo, and SHA so API URLs are built only from safe tokens."""
    if not isinstance(owner, str) or not _OWNER_RE.match(owner) or "--" in owner:
        raise ValueError("Invalid GitHub owner.")
    if not isinstance(repo, str) or not _REPO_RE.match(repo) or ".." in repo or repo == ".":
        raise ValueError("Invalid GitHub repository name.")
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        raise ValueError("Invalid commit SHA (expected 7 to 40 hex characters).")
    return owner, repo, sha.lower()


def parse_commit_url(url: str) -> tuple[str, str, str]:
    """Parse and strictly validate https://github.com/{owner}/{repo}/commit/{sha}."""
    if not isinstance(url, str):
        raise ValueError("commit_url must be a string.")
    match = _COMMIT_URL_RE.match(url)
    if not match:
        raise ValueError("commit_url must match https://github.com/{owner}/{repo}/commit/{sha}.")
    return validate_commit_parts(match.group("owner"), match.group("repo"), match.group("sha"))


def _build_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "RiskGate",
    }
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _http_get(
    url: str,
    headers: dict[str, str],
    timeout: float | tuple[float, float],
) -> requests.Response:
    """Thin wrapper around requests.get for clean monkeypatching in tests."""
    return requests.get(url, headers=headers, timeout=timeout)


def _sleep(seconds: float) -> None:
    """Thin wrapper around time.sleep for clean monkeypatching in tests."""
    time.sleep(seconds)


def _json_message(resp: requests.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            return str(body.get("message", ""))
    except ValueError:
        pass
    return ""


def _rate_limit_message(headers: dict[str, str]) -> str:
    msg = "GitHub API rate limit exceeded."
    reset_ts = headers.get("x-ratelimit-reset", "")
    retry_after = headers.get("retry-after", "")
    if reset_ts.isdigit():
        reset_iso = datetime.fromtimestamp(int(reset_ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        msg += f" Limit resets at {reset_iso}."
    elif retry_after:
        msg += f" Retry after {retry_after}s."
    return msg + " Set GITHUB_TOKEN to raise the hourly limit."


def fetch_commit(owner: str, repo: str, sha: str) -> dict:
    """Fetch a single commit (first page only) from api.github.com with caching."""
    owner, repo, sha = validate_commit_parts(owner, repo, sha)
    cache_key = (owner.lower(), repo.lower(), sha)

    cached = _cache.get(cache_key)
    if cached is not None:
        expires_at, payload = cached
        if time.monotonic() < expires_at:
            _cache.move_to_end(cache_key)
            return copy.deepcopy(payload)
        del _cache[cache_key]

    # Always build the API URL from validated parts; never fetch user-supplied URLs.
    url = f"https://api.github.com/repos/{owner}/{repo}/commits/{sha}"
    req_headers = _build_headers()
    max_attempts = len(RETRY_DELAYS) + 1
    resp: requests.Response | None = None

    for attempt in range(max_attempts):
        try:
            resp = _http_get(url, headers=req_headers, timeout=REQUEST_TIMEOUT)
        except _RETRYABLE_EXCEPTIONS as exc:
            if attempt < len(RETRY_DELAYS):
                delay = RETRY_DELAYS[attempt]
                logger.warning(
                    "GitHub request failed for %s/%s@%s (%s); retrying in %.1fs (attempt %d/%d)",
                    owner,
                    repo,
                    sha,
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    max_attempts,
                )
                _sleep(delay)
                continue
            logger.warning("GitHub request failed for %s/%s@%s (%s)", owner, repo, sha, type(exc).__name__)
            raise GitHubUpstreamError("Could not reach GitHub API.") from exc
        except requests.RequestException as exc:
            logger.warning("GitHub request failed for %s/%s@%s (%s)", owner, repo, sha, type(exc).__name__)
            raise GitHubUpstreamError("Could not reach GitHub API.") from exc

        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < len(RETRY_DELAYS):
            delay = RETRY_DELAYS[attempt]
            logger.warning(
                "GitHub returned HTTP %d for %s/%s@%s; retrying in %.1fs (attempt %d/%d)",
                resp.status_code,
                owner,
                repo,
                sha,
                delay,
                attempt + 1,
                max_attempts,
            )
            close = getattr(resp, "close", None)
            if callable(close):
                close()
            _sleep(delay)
            continue
        break

    assert resp is not None
    headers = {k.lower(): str(v) for k, v in (resp.headers or {}).items()}
    status = resp.status_code

    if status == 404:
        raise CommitNotFoundError(f"Commit {owner}/{repo}@{sha} not found on GitHub.")

    if status in (403, 429):
        body_msg = _json_message(resp)
        is_rate_limit = (
            status == 429
            or headers.get("x-ratelimit-remaining") == "0"
            or "retry-after" in headers
            or "rate limit" in body_msg.lower()
        )
        if is_rate_limit:
            raise GitHubRateLimitError(_rate_limit_message(headers))
        raise GitHubUpstreamError("GitHub API returned 403 Forbidden.")

    if status == 422:
        if "no commit found" in _json_message(resp).lower():
            raise CommitNotFoundError(f"Commit {owner}/{repo}@{sha} not found on GitHub.")
        raise GitHubUpstreamError("GitHub API rejected the commit request (HTTP 422).")

    if status != 200:
        raise GitHubUpstreamError(f"GitHub API returned HTTP {status}.")

    try:
        data = resp.json()
    except ValueError as exc:
        raise GitHubUpstreamError("GitHub API returned invalid JSON.") from exc

    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        raise GitHubUpstreamError("GitHub API returned an unexpected commit payload.")

    parents = data.get("parents")
    if parents is None:
        parents = []
    elif not isinstance(parents, list):
        raise GitHubUpstreamError("GitHub API returned malformed parent metadata.")

    commit_obj = data.get("commit") if isinstance(data.get("commit"), dict) else {}
    author_obj = commit_obj.get("author") if isinstance(commit_obj.get("author"), dict) else {}
    committer_obj = commit_obj.get("committer") if isinstance(commit_obj.get("committer"), dict) else {}

    resolved_sha = data.get("sha") if isinstance(data.get("sha"), str) and data.get("sha") else sha
    html_url = data.get("html_url") if isinstance(data.get("html_url"), str) else (
        f"https://github.com/{owner}/{repo}/commit/{resolved_sha}"
    )
    files = data["files"]
    files_truncated = ('rel="next"' in headers.get("link", "")) or (len(files) >= 300)

    result = {
        "commit": {
            "repo": f"{owner}/{repo}",
            "sha": resolved_sha,
            "message": str(commit_obj.get("message") or ""),
            "author_date": author_obj.get("date") or committer_obj.get("date"),
            "html_url": html_url,
        },
        "parents": parents,
        "files": files,
        "files_truncated": files_truncated,
    }

    _cache[cache_key] = (time.monotonic() + CACHE_TTL_SECONDS, copy.deepcopy(result))
    while len(_cache) > CACHE_MAX_SIZE:
        _cache.popitem(last=False)

    return result
