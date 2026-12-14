"""Part 3.5: conventional (vector) RAG question answering, the baseline for graph_rag.py.

Reuses the Part 2 retrieval pipeline from rag_classifier.py (MiniLM sentence
embeddings + a FAISS inner-product index) for question answering:
  - corpus   = the same 16 headlines the knowledge graph was built from
               (kg/selected_articles.csv)
  - retrieve = the K most similar headlines to the question (cosine >= MIN_SIMILARITY)
  - generate = the same gpt-oss model, settings and system prompt as graph_rag.py,
               but the context is only the retrieved headlines (no graph facts)

Run from the project folder (NRP_KEY must be set unless --no-llm):
    python rag_qa.py                 # the same three questions as graph_rag.py
    python rag_qa.py "Who develops Yescarta?"
    python rag_qa.py --no-llm        # retrieval only
Answers are saved to results/rag_qa_answers.json.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import graph_rag
import rag_classifier

ROOT = Path(__file__).resolve().parent
ARTICLES_PATH = ROOT / "kg" / "selected_articles.csv"
OUT_PATH = ROOT / "results" / "rag_qa_answers.json"
K = rag_classifier.K
MIN_SIMILARITY = rag_classifier.MIN_SIMILARITY


def retrieve(index, articles: pd.DataFrame, question_vec: np.ndarray) -> list[dict]:
    scores, positions = index.search(question_vec, K)
    return [
        {
            "id": articles.at[pos, "news_id"],
            "date": articles.at[pos, "date"],
            "headline": articles.at[pos, "headline"],
            "IIS": int(articles.at[pos, "IIS"]),
            "similarity": round(float(score), 3),
        }
        for score, pos in zip(scores[0], positions[0])
        if pos >= 0 and score >= MIN_SIMILARITY
    ]


def build_context(news: list[dict]) -> str:
    # The IIS label is part of each article's record, just as it is a node in
    # the graph, so both systems can answer market-impact questions.
    lines = "\n".join(
        f"[{n['id']}] {n['date']} (IIS {n['IIS']}): {n['headline']}" for n in news
    )
    return f"Retrieved news:\n{lines or '(none)'}"


def print_result(r: dict) -> None:
    print("=" * 78)
    print(f"Q: {r['question']}")
    print(f"Retrieved news (top {K}, cosine >= {MIN_SIMILARITY}):")
    for n in r["news"]:
        print(f"  [{n['id']}] {n['similarity']:.3f} {n['date']}: {n['headline']}")
    if r.get("answer"):
        print(f"\nA: {r['answer']}\nCited: {', '.join(r['cited']) or '(none)'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "questions", nargs="*", help="default: the three graph_rag.py questions"
    )
    parser.add_argument("--no-llm", action="store_true", help="retrieval only")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    questions = args.questions or graph_rag.QUESTIONS
    api_key = os.getenv("NRP_KEY", "").strip()
    if not args.no_llm and not api_key:
        raise SystemExit("NRP_KEY is missing. Run: source ~/.nrp_env (or use --no-llm)")

    articles = pd.read_csv(ARTICLES_PATH)
    index = rag_classifier.build_index(
        rag_classifier.embed(articles["headline"].tolist())
    )
    question_vecs = rag_classifier.embed(questions)

    results = []
    with requests.Session() as session:
        for i, q in enumerate(questions):
            news = retrieve(index, articles, question_vecs[i : i + 1])
            r = {"question": q, "news": news}
            if not args.no_llm:
                r["answer"] = graph_rag.answer(q, build_context(news), api_key, session)
                r["cited"] = graph_rag.cited(r["answer"])
            print_result(r)
            results.append(r)

    if not args.no_llm:
        args.out.parent.mkdir(exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"\nSaved {len(results)} answers -> {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
