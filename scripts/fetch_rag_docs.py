"""Download pinned RAG markdown documents and verify their SHA-256 hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "backend" / "rag_docs"
SOURCES_FILE = DOCS_DIR / "SOURCES.json"

SOURCES = [
    {
        "source": "eng-practices",
        "license": "CC-BY 3.0",
        "repo": "google/eng-practices",
        "branch": "master",
        "files": [
            "review/index.md",
            "review/emergencies.md",
            "review/developer/index.md",
            "review/developer/cl-descriptions.md",
            "review/developer/small-cls.md",
            "review/developer/handling-comments.md",
            "review/reviewer/index.md",
            "review/reviewer/standard.md",
            "review/reviewer/looking-for.md",
            "review/reviewer/navigate.md",
            "review/reviewer/speed.md",
            "review/reviewer/comments.md",
            "review/reviewer/pushback.md",
        ],
    },
    {
        "source": "owasp-crg",
        "license": "CC-BY-SA 4.0",
        "repo": "OWASP/www-project-code-review-guide",
        "branch": "master",
        "files": [
            "current/chapter_001/introduction.md",
            "current/chapter_001/how-to.md",
            "current/chapter_002/methodology.md",
            "current/chapter_002/methodology2.1.md",
            "current/chapter_002/methodology2.2.md",
            "current/chapter_002/methodology2.3.md",
            "current/chapter_002/methodology2.4.md",
            "current/chapter_002/methodology2.5.md",
            "current/chapter_002/secure-code-review.md",
            "pages/reviewing-code-for-cross-site-request-forgery-issues.md",
        ],
    },
]


def _http_get(url: str, accept: str = "*/*") -> bytes:
    headers = {"User-Agent": "RiskGate-RAG-Fetcher", "Accept": accept}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def _resolve_commit_sha(repo: str, branch: str) -> str:
    url = f"https://api.github.com/repos/{repo}/commits/{branch}"
    payload = json.loads(_http_get(url, accept="application/vnd.github+json").decode("utf-8"))
    sha = payload.get("sha")
    if not sha:
        raise RuntimeError(f"Could not resolve commit SHA for {repo}@{branch}")
    return str(sha)


def _extract_title(text: str, rel_path: str) -> str:
    # Prefer YAML front matter title, then first H1 heading, then filename.
    fm = re.match(r"\A---\s*\n(.*?)\n(?:---|\.\.\.)\s*(?:\n|\Z)", text, flags=re.DOTALL)
    if fm:
        m = re.search(r"(?m)^title\s*:\s*(.+?)\s*$", fm.group(1))
        if m:
            title = m.group(1).strip().strip("\"'")
            if title:
                return title
    h1 = re.search(r"(?m)^#\s+(.+?)\s*#*$", text)
    if h1:
        cleaned = re.sub(r"\s*\{#[^}]+\}\s*$", "", h1.group(1)).strip()
        if cleaned:
            return cleaned
    return Path(rel_path).stem.replace("-", " ").replace("_", " ").title()


def fetch_all() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for spec in SOURCES:
        source = spec["source"]
        repo = spec["repo"]
        branch = spec["branch"]
        sha = _resolve_commit_sha(repo, branch)
        print(f"[{source}] {repo}@{branch} -> {sha[:12]}")

        for rel_file in spec["files"]:
            raw_url = f"https://raw.githubusercontent.com/{repo}/{sha}/{rel_file}"
            blob_url = f"https://github.com/{repo}/blob/{sha}/{rel_file}"
            data = _http_get(raw_url)

            local_rel = f"{source}/{rel_file}"
            dest = DOCS_DIR / local_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Write raw bytes so line endings stay identical to the hashed bytes.
            dest.write_bytes(data)

            text = data.decode("utf-8", errors="replace")
            digest = hashlib.sha256(data).hexdigest()
            records.append(
                {
                    "source": source,
                    "title": _extract_title(text, rel_file),
                    "license": spec["license"],
                    "repository": f"https://github.com/{repo}",
                    "commit_sha": sha,
                    "path": local_rel,
                    "url": blob_url,
                    "sha256": digest,
                    "bytes": len(data),
                }
            )
            print(f"  saved {local_rel} ({len(data)} bytes)")

    SOURCES_FILE.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} entries to {SOURCES_FILE}")


def check_offline() -> int:
    if not SOURCES_FILE.exists():
        print(f"ERROR: {SOURCES_FILE} not found.", file=sys.stderr)
        return 1

    records = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    errors: list[str] = []

    for entry in records:
        rel_path = entry["path"]
        file_path = DOCS_DIR / rel_path
        if not file_path.exists():
            errors.append(f"MISSING: {rel_path}")
            continue
        data = file_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != entry["bytes"]:
            errors.append(f"SIZE MISMATCH: {rel_path} (got {len(data)}, expected {entry['bytes']})")
        if digest != entry["sha256"]:
            errors.append(f"HASH MISMATCH: {rel_path}")

    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1

    print(f"OK: verified {len(records)} files against {SOURCES_FILE.name}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify RAG documentation files.")
    parser.add_argument("--check", action="store_true", help="Verify local files offline against SOURCES.json.")
    args = parser.parse_args()

    if args.check:
        return check_offline()
    try:
        fetch_all()
    except (urllib.error.URLError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
