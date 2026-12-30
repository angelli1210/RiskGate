"""Preprocess, chunk, embed, and store RAG markdown documents in Chroma."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
from pathlib import Path

import chromadb

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DOCS_DIR = BASE_DIR / "rag_docs"
DEFAULT_STORE_DIR = BASE_DIR / "rag_store"

# Two chunking configs to compare in the evaluation report.
# Note: all-MiniLM-L6-v2 truncates inputs at 256 tokens (~190-200 words).
# `small` chunks fit inside that window; `large` chunks (~300 words) have their tail
# truncated during embedding, though the full chunk text is still sent to the LLM.
CONFIGS: dict[str, dict[str, int]] = {
    "small": {"max_words": 120, "overlap_words": 20},
    "large": {"max_words": 300, "overlap_words": 50},
}

MIN_CHUNK_WORDS = 12
_EMBEDDING_FN = None
_EMBEDDING_MODEL_DIR: str | None = None
_DEFAULT_DOWNLOAD_PATH: Path | None = None


def get_store_dir(store_dir: Path | str | None = None) -> Path:
    if store_dir is not None:
        return Path(store_dir)
    env_dir = os.getenv("RAG_STORE", "").strip()
    return Path(env_dir) if env_dir else DEFAULT_STORE_DIR


def collection_name(config: str) -> str:
    if config not in CONFIGS:
        raise ValueError(f"Unknown RAG config {config!r}; expected one of {list(CONFIGS)}")
    return f"rag_{config}"


def get_embedding_function():
    """Return Chroma's local ONNX all-MiniLM-L6-v2 embedder (lazy-loaded)."""
    global _EMBEDDING_FN, _EMBEDDING_MODEL_DIR, _DEFAULT_DOWNLOAD_PATH
    model_dir = os.getenv("CHROMA_MODEL_DIR", "").strip()
    if _EMBEDDING_FN is None or model_dir != _EMBEDDING_MODEL_DIR:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        if model_dir:
            if _DEFAULT_DOWNLOAD_PATH is None:
                _DEFAULT_DOWNLOAD_PATH = ONNXMiniLM_L6_V2.DOWNLOAD_PATH
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = Path(model_dir).expanduser() / "all-MiniLM-L6-v2"
        elif _DEFAULT_DOWNLOAD_PATH is not None:
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = _DEFAULT_DOWNLOAD_PATH
        _EMBEDDING_FN = ONNXMiniLM_L6_V2()
        _EMBEDDING_MODEL_DIR = model_dir
    return _EMBEDDING_FN


def extract_front_matter_title(raw_text: str) -> str | None:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    fm = re.match(r"\A---\s*\n(.*?)\n(?:---|\.\.\.)\s*(?:\n|\Z)", text, flags=re.DOTALL)
    if not fm:
        return None
    m = re.search(r"(?m)^title\s*:\s*(.+?)\s*$", fm.group(1))
    if not m:
        return None
    title = m.group(1).strip().strip("\"'")
    return title or None


def clean_markdown(raw_text: str) -> str:
    """Strip front matter, Liquid/Jekyll tags, HTML, and link targets, keeping text and headings."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip YAML front matter at start of file.
    text = re.sub(r"\A---\s*\n.*?\n(?:---|\.\.\.)\s*(?:\n|\Z)", "", text, count=1, flags=re.DOTALL)

    # Strip HTML comments and Jekyll/Liquid tags plus Kramdown attribute lists/anchors.
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"\{%.*?%\}", "", text, flags=re.DOTALL)
    text = re.sub(r"\{\{.*?\}\}", "", text, flags=re.DOTALL)
    text = re.sub(r"\{:[^}\n]+\}", "", text)
    text = re.sub(r"\s*\{#[A-Za-z0-9_.:-]+\}", "", text)

    # Keep link/image text and drop link targets and reference definitions.
    text = re.sub(r"!\[([^\]]*)\]\((?:[^()]*|\([^()]*\))*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\((?:[^()]*|\([^()]*\))*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", text)
    text = re.sub(r"(?m)^\s*\[[^\]]+\]:\s*\S+.*$", "", text)
    text = re.sub(r"<(?:https?://|mailto:)[^>]+>", "", text)

    # Replace block HTML tags with newlines so adjacent text does not glue together, then drop inline tags.
    text = re.sub(
        r"</?(?:br|p|div|li|ul|ol|tr|td|th|table|section|article|header|footer|hr|h[1-6])\b[^>]*>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)
    text = html.unescape(text)

    # Collapse horizontal whitespace per line and keep at most one blank line between paragraphs.
    lines = [re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_sections(cleaned_text: str, doc_title: str) -> list[tuple[str, str]]:
    """Split cleaned markdown by ATX headings and attach the full heading path to each section."""
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_fence = False

    def current_heading() -> str:
        if heading_stack:
            return " > ".join(title for _, title in heading_stack)
        return doc_title

    for line in cleaned_text.split("\n"):
        if line.startswith("```") or line.startswith("~~~"):
            in_fence = not in_fence
            buf.append(line)
            continue

        m = None if in_fence else re.match(r"^(#{1,6})\s+(.+?)\s*#*$", line)
        if m:
            body = "\n".join(buf).strip()
            if body:
                sections.append((current_heading(), body))
            buf = []

            level = len(m.group(1))
            heading_text = m.group(2).strip()
            # Keep document title at root when a file starts directly at H2+.
            if level > 1 and not heading_stack and doc_title:
                heading_stack.append((1, doc_title))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))
        else:
            buf.append(line)

    tail = "\n".join(buf).strip()
    if tail:
        sections.append((current_heading(), tail))
    return sections


def chunk_section(heading: str, body: str, max_words: int, overlap_words: int) -> list[str]:
    """Split a section at paragraph/sentence boundaries with overlap and prepend its heading path."""
    if len(body.split()) < MIN_CHUNK_WORDS:
        return []

    heading_words = len(heading.split())
    body_budget = max(20, max_words - heading_words)
    overlap_budget = min(overlap_words, body_budget // 2)

    # Break paragraphs into sentences; slice any oversized sentence so packing always respects body_budget.
    units: list[tuple[str, str]] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    for para in paragraphs:
        para_flat = re.sub(r"\s*\n\s*", " ", para)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para_flat) if s.strip()]
        for s_idx, sent in enumerate(sentences):
            sep = "\n\n" if s_idx == 0 else " "
            words = sent.split()
            if len(words) <= body_budget:
                units.append((sent, sep))
            else:
                step = max(1, overlap_budget)
                for i in range(0, len(words), step):
                    units.append((" ".join(words[i : i + step]), sep if i == 0 else " "))

    if not units:
        return []

    def render(items: list[tuple[str, str]]) -> str:
        out = items[0][0]
        for txt, sep in items[1:]:
            out += sep + txt
        return out

    raw_chunks: list[str] = []
    current: list[tuple[str, str]] = []
    current_words = 0

    for unit_text, unit_sep in units:
        u_words = len(unit_text.split())
        if not current:
            current = [(unit_text, "")]
            current_words = u_words
            continue
        if current_words + u_words <= body_budget:
            current.append((unit_text, unit_sep))
            current_words += u_words
            continue

        raw_chunks.append(render(current))

        # Carry trailing sentences (or trailing words if the last unit is long) as overlap.
        overlap_items: list[tuple[str, str]] = []
        ov_words = 0
        max_ov = min(overlap_budget, max(0, body_budget - u_words))
        if max_ov > 0:
            for prev_text, prev_sep in reversed(current):
                pw = len(prev_text.split())
                if ov_words + pw <= max_ov:
                    overlap_items.append((prev_text, prev_sep))
                    ov_words += pw
                else:
                    if not overlap_items:
                        tail = " ".join(prev_text.split()[-max_ov:])
                        overlap_items.append((tail, ""))
                        ov_words = len(tail.split())
                    break
            overlap_items.reverse()
            if overlap_items:
                overlap_items[0] = (overlap_items[0][0], "")

        current = overlap_items + [(unit_text, unit_sep if overlap_items else "")]
        current_words = ov_words + u_words

    if current:
        raw_chunks.append(render(current))

    return [f"{heading}\n\n{chunk}" for chunk in raw_chunks if len(chunk.split()) >= MIN_CHUNK_WORDS]


def _load_sources_map(docs_dir: Path) -> dict[str, dict]:
    sources_path = docs_dir / "SOURCES.json"
    if not sources_path.exists():
        return {}
    entries = json.loads(sources_path.read_text(encoding="utf-8"))
    return {entry["path"]: entry for entry in entries}


def load_and_chunk(config: str, docs_dir: Path | str | None = None) -> tuple[list[dict], dict]:
    """Load markdown files, deduplicate identical cleaned texts, and produce deterministic chunks."""
    if config not in CONFIGS:
        raise ValueError(f"Unknown RAG config {config!r}; expected one of {list(CONFIGS)}")

    root = Path(docs_dir) if docs_dir is not None else DEFAULT_DOCS_DIR
    sources_map = _load_sources_map(root)
    cfg = CONFIGS[config]

    md_files = sorted(root.rglob("*.md"), key=lambda p: p.relative_to(root).as_posix())
    seen_hashes: dict[str, str] = {}
    chunks: list[dict] = []
    duplicates_skipped = 0

    for md_path in md_files:
        rel_path = md_path.relative_to(root).as_posix()
        raw_text = md_path.read_text(encoding="utf-8", errors="replace")
        cleaned = clean_markdown(raw_text)
        if not cleaned:
            continue

        # Detect duplicate files whose cleaned text is identical (e.g. methodology2.4 and 2.5).
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            duplicates_skipped += 1
            continue
        seen_hashes[digest] = rel_path

        src_meta = sources_map.get(rel_path, {})
        fallback_title = md_path.stem.replace("-", " ").replace("_", " ").title()
        doc_title = src_meta.get("title") or extract_front_matter_title(raw_text) or fallback_title
        source_name = src_meta.get("source") or (rel_path.split("/")[0] if "/" in rel_path else "local")
        url = src_meta.get("url", "")
        license_name = src_meta.get("license", "")

        chunk_idx = 0
        for heading, body in split_sections(cleaned, doc_title):
            for text in chunk_section(heading, body, cfg["max_words"], cfg["overlap_words"]):
                chunks.append(
                    {
                        "id": f"{config}:{rel_path}:{chunk_idx:04d}",
                        "text": text,
                        "metadata": {
                            "source": source_name,
                            "title": doc_title,
                            "heading": heading,
                            "path": rel_path,
                            "url": url,
                            "license": license_name,
                        },
                    }
                )
                chunk_idx += 1

    stats = {
        "files_total": len(md_files),
        "files_kept": len(seen_hashes),
        "duplicates_skipped": duplicates_skipped,
        "chunks_total": len(chunks),
    }
    return chunks, stats


def build_index(
    config: str = "all",
    docs_dir: Path | str | None = None,
    store_dir: Path | str | None = None,
    embedding_fn=None,
) -> dict[str, dict]:
    """Rebuild one or all Chroma collections from scratch and return build stats."""
    targets = list(CONFIGS) if config == "all" else [config]
    target_store = get_store_dir(store_dir)
    target_store.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(target_store))
    ef = embedding_fn if embedding_fn is not None else get_embedding_function()
    summary: dict[str, dict] = {}

    for cfg_name in targets:
        col_name = collection_name(cfg_name)
        chunks, stats = load_and_chunk(cfg_name, docs_dir=docs_dir)

        try:
            client.delete_collection(name=col_name)
        except Exception:
            pass

        col = client.create_collection(
            name=col_name,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )

        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            col.add(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
            )
        summary[cfg_name] = stats

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Chroma RAG vector store.")
    parser.add_argument("--build", action="store_true", help="Rebuild collections from scratch.")
    parser.add_argument("--config", choices=["small", "large", "all"], default="all")
    args = parser.parse_args()

    if not args.build:
        parser.print_help()
        return 1

    summary = build_index(config=args.config)
    for cfg_name, stats in summary.items():
        print(
            f"[{cfg_name}] chunks={stats['chunks_total']} "
            f"files_kept={stats['files_kept']}/{stats['files_total']} "
            f"duplicates_skipped={stats['duplicates_skipped']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
