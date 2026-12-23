"""Measure how often each retriever puts a correct section near the top.

The question set (data/eval_questions.jsonl) is written in everyday Thai, not in the words of
the law, and each question lists every section that answers it. A question counts as a hit
at k when any of those sections is in the top k.

Writes docs/retrieval_eval.md (summary) and docs/retrieval_eval_per_question.csv
(rank of the first correct section for every retriever and question).

Usage: uv run law-eval [--models MODEL ...]
"""

import argparse
import csv
import json
import platform
import time
from dataclasses import dataclass, field

from thai_law_rag.config import DEFAULT_EMBEDDING_MODEL, EVAL_PATH, ROOT
from thai_law_rag.corpus import load_sections
from thai_law_rag.retrieve import Retriever

KS = (1, 3, 5)
REPORT_PATH = ROOT / "docs" / "retrieval_eval.md"
PER_QUESTION_PATH = ROOT / "docs" / "retrieval_eval_per_question.csv"


@dataclass
class Result:
    name: str
    recall: dict[int, float]
    mrr: float
    ms_per_query: float
    misses: list[str]
    # one row per question: question, relevant section ids, rank of the first correct one (None if not in top 10)
    ranks: list[tuple[str, list[str], int | None, list[str]]] = field(default_factory=list)


def load_questions() -> list[dict]:
    with EVAL_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score(retriever: Retriever, method: str, questions: list[dict], name: str) -> Result:
    hits = {k: 0 for k in KS}
    reciprocal_ranks = 0.0
    misses = []
    ranks = []
    retriever.search("อุ่นเครื่อง", method=method)  # load the model before timing
    start = time.perf_counter()
    for q in questions:
        ranked = [h.section.id for h in retriever.search(q["question"], k=10, method=method)]
        relevant = set(q["relevant"])
        first = next((i + 1 for i, sid in enumerate(ranked) if sid in relevant), None)
        ranks.append((q["question"], q["relevant"], first, ranked[:5]))
        if first:
            reciprocal_ranks += 1 / first
        for k in KS:
            hits[k] += bool(first and first <= k)
        if not first or first > 5:
            misses.append(q["question"])
    elapsed = (time.perf_counter() - start) * 1000 / len(questions)
    n = len(questions)
    return Result(name, {k: hits[k] / n for k in KS}, reciprocal_ranks / n, elapsed, misses, ranks)


def write_per_question(results: list[Result], path=PER_QUESTION_PATH) -> None:
    """Rank of the first correct section for every (retriever, question): the table's raw data."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["retriever", "question", "relevant", "first_correct_rank", "top5"])
        for r in results:
            for question, relevant, first, top5 in r.ranks:
                writer.writerow([r.name, question, "|".join(relevant), first or "", "|".join(top5)])


def to_markdown(results: list[Result], n_questions: int, n_sections: int) -> str:
    lines = [
        "# Retrieval evaluation",
        "",
        f"{n_questions} questions in everyday Thai over {n_sections} sections of 8 Acts. "
        "Recall@k: share of questions with a correct section in the top k. "
        "MRR@10: mean of 1/rank of the first correct section. "
        f"Timings (CPU only) measured on {platform.system()} {platform.machine()}. "
        "Per-question ranks: [retrieval_eval_per_question.csv](retrieval_eval_per_question.csv).",
        "",
        "| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | ms / query |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        recalls = " | ".join(f"{r.recall[k]:.2f}" for k in KS)
        lines.append(f"| {r.name} | {recalls} | {r.mrr:.2f} | {r.ms_per_query:.0f} |")
    best = max(results, key=lambda r: (r.recall[5], r.mrr))
    lines += ["", f"## Questions the best retriever ({best.name}) misses in the top 5", ""]
    lines += [f"- {q}" for q in best.misses] or ["- none"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=[DEFAULT_EMBEDDING_MODEL])
    args = parser.parse_args()

    sections = load_sections()
    questions = load_questions()
    results: list[Result] = []
    for i, model in enumerate(args.models):
        retriever = Retriever(sections, model=model)
        short = model.split("/")[-1]
        if i == 0:
            results.append(score(retriever, "bm25", questions, "BM25 (PyThaiNLP newmm)"))
        results.append(score(retriever, "dense", questions, f"Dense: {short}"))
        results.append(score(retriever, "hybrid", questions, f"Hybrid (RRF): BM25 + {short}"))
        for r in results[-2:]:
            print(f"{r.name:60s} R@1 {r.recall[1]:.2f}  R@5 {r.recall[5]:.2f}  MRR {r.mrr:.2f}")
    print(f"{results[0].name:60s} R@1 {results[0].recall[1]:.2f}  R@5 {results[0].recall[5]:.2f}")

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(to_markdown(results, len(questions), len(sections)), encoding="utf-8")
    write_per_question(results)
    print(f"wrote {REPORT_PATH.relative_to(ROOT)} and {PER_QUESTION_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
