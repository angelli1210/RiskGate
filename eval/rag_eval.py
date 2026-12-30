"""Systematic retrieval and end-to-end RAG evaluation script."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import chromadb

import llm
import rag
import rag_index

QUESTIONS_FILE = Path(__file__).resolve().parent / "rag_questions.json"
RESULTS_FILE = Path(__file__).resolve().parent / "rag_eval_results.json"

REFUSAL_PHRASES = (
    "do not cover",
    "don't cover",
    "not covered",
    "cannot answer",
    "not enough information",
)


def _gold_sections(gold: dict | list[dict] | None) -> list[dict]:
    if not gold:
        return []
    return gold if isinstance(gold, list) else [gold]


def _matches_section(item: dict, section: dict) -> bool:
    if item.get("path") != section["path"]:
        return False
    heading = item.get("heading", "").lower()
    if "heading" in section:
        return heading == section["heading"].lower()
    if "heading_contains" in section:
        return section["heading_contains"].lower() in heading
    return False


def _is_gold_match(item: dict, gold: dict | list[dict] | None) -> bool:
    return any(_matches_section(item, section) for section in _gold_sections(gold))


def _get_must_include(q: dict) -> list[str]:
    if q.get("must_include") is not None:
        return q["must_include"]
    gold = q.get("gold")
    if isinstance(gold, dict):
        return gold.get("must_include", [])
    return []


def _load_collection_metadatas(config: str) -> list[dict]:
    client = chromadb.PersistentClient(path=str(rag_index.get_store_dir()))
    col_name = rag_index.collection_name(config)
    try:
        col = client.get_collection(name=col_name)
    except Exception as exc:
        raise SystemExit(
            f"ERROR: Collection {col_name!r} not found. Run: python backend/rag_index.py --build --config all"
        ) from exc

    metadatas = (col.get(include=["metadatas"]).get("metadatas")) or []
    if not metadatas:
        raise SystemExit(f"ERROR: Collection {col_name!r} is empty.")
    return metadatas


def validate_gold_headings(questions: list[dict], configs: list[str]) -> None:
    """Fail loudly if any gold section does not exist in the indexed documents."""
    missing: list[str] = []
    for cfg in configs:
        metadatas = _load_collection_metadatas(cfg)
        for q in questions:
            if not q["answerable"]:
                continue
            sections = _gold_sections(q.get("gold"))
            if not sections:
                missing.append(f"[{cfg}] {q['id']}: no gold sections configured")
                continue
            for section in sections:
                found = any(_matches_section(m, section) for m in metadatas)
                if not found:
                    if "heading" in section:
                        matcher = f"heading={section['heading']!r}"
                    else:
                        matcher = f"heading_contains={section.get('heading_contains')!r}"
                    missing.append(f"[{cfg}] {q['id']}: path={section['path']!r}, {matcher}")
    if missing:
        msg = "Gold heading validation failed:\n" + "\n".join(f"  - {line}" for line in missing)
        raise SystemExit(msg)


def _score_summary(scores: list[float]) -> dict:
    if not scores:
        return {"min": None, "mean": None, "max": None, "values": []}
    return {
        "min": round(min(scores), 4),
        "mean": round(sum(scores) / len(scores), 4),
        "max": round(max(scores), 4),
        "values": [round(s, 4) for s in scores],
    }


def evaluate_retrieval(questions: list[dict], config: str, k: int = 4) -> dict:
    rows: list[dict] = []
    hit1 = 0
    hit4 = 0
    rr_sum = 0.0
    answerable_scores: list[float] = []
    unanswerable_scores: list[float] = []
    answerable_count = 0

    for q in questions:
        passages = rag.retrieve(q["question"], k=k, config=config)
        top1 = passages[0] if passages else None
        top1_score = top1["score"] if top1 else 0.0

        rank = None
        if q["answerable"]:
            answerable_count += 1
            answerable_scores.append(top1_score)
            for idx, p in enumerate(passages, start=1):
                if _is_gold_match(p, q["gold"]):
                    rank = idx
                    break
            if rank == 1:
                hit1 += 1
            if rank is not None:
                hit4 += 1
                rr_sum += 1.0 / rank
        else:
            unanswerable_scores.append(top1_score)

        rows.append(
            {
                "id": q["id"],
                "answerable": q["answerable"],
                "rank": rank,
                "top1_score": top1_score,
                "top1_path": top1["path"] if top1 else "",
                "top1_heading": top1["heading"] if top1 else "",
            }
        )

    ans_summary = _score_summary(answerable_scores)
    unans_summary = _score_summary(unanswerable_scores)
    suggested_min_score = None
    if answerable_scores and unanswerable_scores:
        suggested_min_score = round((min(answerable_scores) + max(unanswerable_scores)) / 2, 4)

    return {
        "config": config,
        "k": k,
        "hit_at_1": round(hit1 / answerable_count, 4) if answerable_count else 0.0,
        "hit_at_4": round(hit4 / answerable_count, 4) if answerable_count else 0.0,
        "mrr": round(rr_sum / answerable_count, 4) if answerable_count else 0.0,
        "answerable_top1_scores": ans_summary,
        "unanswerable_top1_scores": unans_summary,
        "suggested_min_score": suggested_min_score,
        "per_question": rows,
    }


def _print_retrieval_report(report: dict) -> None:
    print(f"\n=== Retrieval Evaluation: config={report['config']} ===")
    print(
        f"Hit@1={report['hit_at_1']:.2f}  "
        f"Hit@4={report['hit_at_4']:.2f}  "
        f"MRR={report['mrr']:.3f}"
    )
    ans = report["answerable_top1_scores"]
    unans = report["unanswerable_top1_scores"]
    print(f"Answerable top-1 scores:   min={ans['min']} mean={ans['mean']} max={ans['max']} {ans['values']}")
    print(f"Unanswerable top-1 scores: min={unans['min']} mean={unans['mean']} max={unans['max']} {unans['values']}")
    print(f"Midpoint candidate for MIN_SCORE: {report['suggested_min_score']} (current MIN_SCORE={rag.MIN_SCORE})")
    print(f"{'ID':<5} {'Ans':<5} {'Rank':<6} {'Score':<8} {'Top-1 Heading'}")
    print("-" * 72)
    for r in report["per_question"]:
        rank_str = "-" if not r["answerable"] else (str(r["rank"]) if r["rank"] else "MISS")
        print(f"{r['id']:<5} {str(r['answerable']):<5} {rank_str:<6} {r['top1_score']:<8.4f} {r['top1_heading']}")


def evaluate_answers(questions: list[dict], config: str, k: int = 4) -> dict:
    if llm.get_chat_model() is None:
        raise SystemExit(
            "ERROR: --answers requires LLM_MODEL and the matching provider API key to be set."
        )

    records: list[dict] = []
    answerable_total = 0
    unanswerable_total = 0
    valid_citations_count = 0
    gold_cited_count = 0
    phrases_found_total = 0
    phrases_expected_total = 0
    refused_count = 0

    for q in questions:
        res = rag.answer(q["question"], k=k, config=config)
        answer_text = res["answer"]
        answer_lower = answer_text.lower()

        # Verify every citation marker remaining in the answer is in 1..len(passages).
        markers = [int(n) for n in re.findall(r"\[(\d+)\]", answer_text)]
        markers_in_range = all(1 <= n <= len(res["passages"]) for n in markers)

        entry = {
            "id": q["id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "mode": res["mode"],
            "grounded": res["grounded"],
            "top1_score": res["passages"][0]["score"] if res["passages"] else 0.0,
            "citations_valid": markers_in_range and (res["grounded"] if q["answerable"] else True),
            "answer": answer_text,
            "citations": res["citations"],
        }

        if q["answerable"]:
            answerable_total += 1
            if entry["citations_valid"]:
                valid_citations_count += 1

            gold_cited = any(_is_gold_match(c, q["gold"]) for c in res["citations"])
            if gold_cited:
                gold_cited_count += 1

            must = _get_must_include(q)
            found_phrases = [p for p in must if p.lower() in answer_lower]
            phrases_found_total += len(found_phrases)
            phrases_expected_total += len(must)

            entry["gold_cited"] = gold_cited
            entry["must_include_found"] = found_phrases
            entry["must_include_share"] = round(len(found_phrases) / len(must), 4) if must else 1.0
        else:
            unanswerable_total += 1
            refused = res["mode"] == "insufficient_evidence" or (
                not res["grounded"] and any(p in answer_lower for p in REFUSAL_PHRASES)
            )
            if refused:
                refused_count += 1
            entry["refused"] = refused

        records.append(entry)

    summary = {
        "config": config,
        "citation_validity_rate": round(valid_citations_count / answerable_total, 4) if answerable_total else 0.0,
        "gold_section_cited_rate": round(gold_cited_count / answerable_total, 4) if answerable_total else 0.0,
        "must_include_phrase_share": (
            round(phrases_found_total / phrases_expected_total, 4) if phrases_expected_total else 0.0
        ),
        "unanswerable_refusal_rate": (
            round(refused_count / unanswerable_total, 4) if unanswerable_total else 0.0
        ),
        "answers": records,
    }

    print(f"\n=== Answer Evaluation: config={config} ===")
    print(f"Citation validity (answerable): {valid_citations_count}/{answerable_total}")
    print(f"Gold section cited:             {gold_cited_count}/{answerable_total}")
    print(f"must_include phrases found:     {phrases_found_total}/{phrases_expected_total} ({summary['must_include_phrase_share']:.2%})")
    print(f"Unanswerable refused:           {refused_count}/{unanswerable_total}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and optional LLM answers.")
    parser.add_argument("--answers", action="store_true", help="Also run rag.answer() for all 12 questions.")
    parser.add_argument(
        "--answer-config",
        choices=list(rag_index.CONFIGS),
        default=os.getenv("RAG_CONFIG", "small"),
        help="Chunk config used with --answers (default: RAG_CONFIG or small).",
    )
    args = parser.parse_args()

    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    configs = list(rag_index.CONFIGS)
    validate_gold_headings(questions, configs)

    results: dict = {"min_score": rag.MIN_SCORE, "retrieval": {}}
    for cfg in configs:
        rep = evaluate_retrieval(questions, config=cfg, k=4)
        results["retrieval"][cfg] = rep
        _print_retrieval_report(rep)

    if args.answers:
        results["answers"] = evaluate_answers(questions, config=args.answer_config, k=4)

    RESULTS_FILE.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved evaluation results to {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
