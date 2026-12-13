"""Part 2.2: classify financial news headlines with gpt-oss plus retrieved context (RAG).

For each headline in the LLM evaluation sample (datasets/llm_eval_sample.csv,
the same 500 rows llm_classifier.py scored), the classifier:
  1. Embeds every top-10-company headline (train + validation + test) with
     all-MiniLM-L6-v2 and stores the vectors in a FAISS inner-product index
     (cosine similarity, since the vectors are normalized).
  2. Uses the target headline's own vector as the query and retrieves the K
     most similar headlines that
       - were published strictly before the target's date (no same-day news),
       - are not the target itself or a copy of its text,
       - are not copies of each other, and
       - have cosine similarity >= MIN_SIMILARITY.
     Headlines from any of the ten companies may be retrieved. Their IIS scores
     are never shown to the LLM.
  3. If nothing qualifies, falls back to the plain LLM-only prompt and marks
     the row as a fallback, so those rows can be reported separately.
  4. Sends the target and retrieved headlines to gpt-oss with the same model,
     temperature, retries and answer parsing as llm_classifier.py.
  5. Appends each prediction to datasets/rag_predictions.csv as it arrives
     (run again to resume), then reports accuracy, macro precision/recall/F1
     and the confusion matrix, compares with the LLM-only predictions on the
     same rows, and saves results/rag_metrics.json.

Usage (NRP_KEY must be set):
    python rag_classifier.py               # classify the 500-row sample
    python rag_classifier.py --dry-run     # retrieval + prompts only, no LLM calls
    python rag_classifier.py --restart     # discard saved predictions
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import faiss
import numpy as np
import pandas as pd
import requests

import common
import llm_classifier
import utils

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 5                  # headlines retrieved per target
MIN_SIMILARITY = 0.30  # cosine similarity below this counts as "not relevant"
SEARCH_STEP = 256      # neighbours fetched per FAISS search before date filtering

RAG_SYSTEM_PROMPT = llm_classifier.SYSTEM_PROMPT + """

You may also be given earlier related headlines, all published before the target
headline, as background context. They are unlabeled. Use them only to judge how
new, surprising or important the target headline is. Score only the target headline."""

PREDICTION_COLUMNS = [
    "row_id", "date", "symbol", "headline", "IIS", "predicted_IIS", "status",
    "fallback", "n_retrieved", "retrieved",
]


# ------------------------------------------------------- step 1: vector store

def build_corpus() -> tuple[pd.DataFrame, int]:
    """All top-10-company headlines, in train / validation / test order.

    Returns the corpus and the position of the first test row, so test row_id
    r is corpus position test_offset + r.
    """
    train_df, val_df, test_df = utils.load_datasets(utils.path_dataset())
    corpus = pd.concat([train_df, val_df, test_df], ignore_index=True)
    corpus["date"] = pd.to_datetime(corpus["date"]).dt.normalize()
    # Text key used to spot duplicate copies of the same headline.
    corpus["text_key"] = corpus[common.COLUMN].astype(str).str.lower().str.split().str.join(" ")
    return corpus, len(train_df) + len(val_df)


def embed(texts: list[str]) -> np.ndarray:
    """Normalized MiniLM sentence embeddings (float32, one row per text)."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(EMBED_MODEL)
    vecs = encoder.encode(texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
    return np.asarray(vecs, dtype="float32")


def load_or_embed(corpus: pd.DataFrame) -> np.ndarray:
    """Embed the corpus once and cache the vectors in datasets/."""
    cache = utils.path_dataset() / "rag_embeddings.npy"
    if cache.is_file():
        vecs = np.load(cache)
        if len(vecs) == len(corpus):
            print(f"Using cached embeddings: {cache.name} {vecs.shape}")
            return vecs
    vecs = embed(corpus[common.COLUMN].astype(str).tolist())
    np.save(cache, vecs)
    return vecs


def build_index(vecs: np.ndarray) -> faiss.Index:
    # Inner product on normalized vectors = cosine similarity; exact search.
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    print(f"Indexed {index.ntotal} headlines, dim {vecs.shape[1]}")
    return index


# ---------------------------------------------------------- step 2: retrieval

def retrieve(index: faiss.Index, vecs: np.ndarray, corpus: pd.DataFrame, target_pos: int,
             k: int = K, min_similarity: float = MIN_SIMILARITY) -> list[dict]:
    """Return up to k earlier, distinct headlines most similar to the target.

    Searches in growing batches because the date filter can reject many of
    the nearest neighbours (for example, later news about the same event).
    """
    target_date = corpus.at[target_pos, "date"]
    query = vecs[target_pos:target_pos + 1]
    n = SEARCH_STEP
    while True:
        sims, ids = index.search(query, min(n, index.ntotal))
        picked: list[dict] = []
        seen = {corpus.at[target_pos, "text_key"]}  # excludes the target and its copies
        for sim, pos in zip(sims[0], ids[0]):
            if pos < 0:
                continue
            if sim < min_similarity:
                return picked  # results are sorted, so nothing further qualifies
            row = corpus.iloc[pos]
            if pos == target_pos or row["date"] >= target_date or row["text_key"] in seen:
                continue
            seen.add(row["text_key"])
            picked.append({
                "date": row["date"].strftime("%Y-%m-%d"),
                "symbol": row["symbol"],
                "headline": row[common.COLUMN],
                "similarity": round(float(sim), 4),
            })
            if len(picked) == k:
                return picked
        if n >= index.ntotal:
            return picked
        n *= 4


# ------------------------------------------------------------- step 3: prompt

def build_messages(symbol: str, headline: str, retrieved: list[dict]) -> list[dict]:
    """Chat messages for one target. With no retrieved context this is exactly
    the LLM-only prompt (the fallback).
    """
    if not retrieved:
        return [
            {"role": "system", "content": llm_classifier.SYSTEM_PROMPT},
            {"role": "user", "content": llm_classifier.build_user_message(symbol, headline)},
        ]
    context = "\n".join(
        f"{i}. {r['date']} | {r['symbol']} | {r['headline']}" for i, r in enumerate(retrieved, 1)
    )
    user = (
        f"{llm_classifier.build_user_message(symbol, headline)}\n\n"
        f"Earlier related headlines (most similar first, context only):\n{context}"
    )
    return [{"role": "system", "content": RAG_SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ----------------------------------------------------------- step 4: classify

def retrieve_for_sample(sample: pd.DataFrame, corpus: pd.DataFrame, test_offset: int,
                        index: faiss.Index, vecs: np.ndarray) -> list[list[dict]]:
    results = []
    for row in sample.itertuples(index=False):
        pos = test_offset + int(str(row.row_id))
        if corpus.at[pos, common.COLUMN] != row.headline:
            raise ValueError("llm_eval_sample.csv no longer matches test.csv; rerun the LLM sampling")
        results.append(retrieve(index, vecs, corpus, pos))
    return results


def classify_sample(sample: pd.DataFrame, retrievals: list[list[dict]], api_key: str,
                    output_path, restart: bool) -> pd.DataFrame:
    """Classify every sampled headline, appending results to output_path."""
    if restart or not output_path.is_file():
        pd.DataFrame(columns=PREDICTION_COLUMNS).to_csv(output_path, index=False)
    done_ids = set(pd.read_csv(output_path)["row_id"].astype(int))
    if done_ids:
        print(f"Resuming: {len(done_ids)} rows already done")

    todo = [(row, ret) for row, ret in zip(sample.itertuples(index=False), retrievals)
            if int(str(row.row_id)) not in done_ids]
    with requests.Session() as session:
        for count, (row, retrieved) in enumerate(todo, start=1):
            messages = build_messages(str(row.symbol), str(row.headline), retrieved)
            try:
                predicted, status = common.request_score(messages, api_key, session), "ok"
            except common.LLMError as error:
                predicted, status = pd.NA, f"failed: {error}"
            record = pd.DataFrame([[
                row.row_id, row.date, row.symbol, row.headline, row.IIS, predicted, status,
                not retrieved, len(retrieved), json.dumps(retrieved),
            ]], columns=PREDICTION_COLUMNS)
            record.to_csv(output_path, mode="a", header=False, index=False)
            print(f"[{count}/{len(todo)}] {row.symbol} | true {row.IIS} | predicted {predicted} "
                  f"| context {len(retrieved)} | {str(row.headline)[:60]}")
    return pd.read_csv(output_path)


# ------------------------------------------------------------- step 5: report

def score(df: pd.DataFrame, column: str = "predicted_IIS") -> dict:
    return utils.evaluate_predictions(df["IIS"].astype(int).to_numpy(), df[column].astype(int).to_numpy())


def report(predictions: pd.DataFrame) -> None:
    valid = predictions.loc[predictions["status"] == "ok"]
    fallback = predictions["fallback"].astype(str).str.lower() == "true"
    print("\n=== RAG classification (gpt-oss + retrieved headlines) ===")
    print(f"Model: {common.MODEL} | temperature: {common.TEMPERATURE} | embeddings: {EMBED_MODEL} "
          f"| FAISS IndexFlatIP | K={K} | min similarity {MIN_SIMILARITY}")
    print(f"Evaluated rows: {len(predictions)} | valid: {len(valid)} | failed: {len(predictions) - len(valid)} "
          f"| fallback (no earlier relevant headline): {int(fallback.sum())}")
    print(f"Average headlines retrieved: {predictions['n_retrieved'].mean():.2f}")
    if valid.empty:
        print("No valid predictions to score.")
        return

    results = {"rag": score(valid)}
    common.print_metrics("RAG, LLM evaluation sample", results["rag"])

    # LLM-only on the same rows, for section 2.3.
    llm_path = utils.path_dataset() / "llm_predictions.csv"
    if llm_path.is_file():
        llm = pd.read_csv(llm_path)
        llm = llm.loc[llm["status"] == "ok", ["row_id", "predicted_IIS"]]
        both = valid.merge(llm, on="row_id", suffixes=("", "_llm"))
        if not both.empty:
            results["llm_same_rows"] = score(both, "predicted_IIS_llm")
            results["rag_same_rows"] = score(both)
            print(f"\nOn the {len(both)} rows both classifiers answered: "
                  f"LLM macro-F1 {results['llm_same_rows']['macro_f1']:.4f}, "
                  f"RAG macro-F1 {results['rag_same_rows']['macro_f1']:.4f}")
            both = both.astype({"IIS": int, "predicted_IIS": int, "predicted_IIS_llm": int})
            changed = both.loc[both["predicted_IIS"] != both["predicted_IIS_llm"]].copy()
            changed["effect"] = np.select(
                [changed["predicted_IIS"] == changed["IIS"], changed["predicted_IIS_llm"] == changed["IIS"]],
                ["helped", "hurt"], "neither")
            changed_path = utils.path_dataset() / "rag_vs_llm_changes.csv"
            changed.to_csv(changed_path, index=False)
            print(f"Retrieval changed {len(changed)} predictions: "
                  f"{(changed['effect'] == 'helped').sum()} helped, {(changed['effect'] == 'hurt').sum()} hurt "
                  f"(details, with retrieved headlines, in {changed_path.name})")

    results["counts"] = {
        "evaluated_rows": len(predictions), "valid_predictions": len(valid),
        "failed_predictions": len(predictions) - len(valid), "fallback_rows": int(fallback.sum()),
        "mean_retrieved": float(predictions["n_retrieved"].mean()),
    }
    results["settings"] = {
        "llm": common.MODEL, "temperature": common.TEMPERATURE, "max_attempts": common.MAX_ATTEMPTS,
        "embedding_model": EMBED_MODEL, "vector_store": "FAISS IndexFlatIP (exact cosine search)",
        "corpus": "all top-10-company headlines (train + validation + test)",
        "chunking": "none: each headline is one document (headlines are short)",
        "k": K, "min_similarity": MIN_SIMILARITY,
        "filters": "published strictly before the target date; target and duplicate texts removed",
        "ranking": "cosine similarity, highest first",
        "fallback": "no qualifying headline -> LLM-only prompt, row marked fallback",
        "labels_shown_to_llm": False,
    }
    out_dir = utils.path_dataset().parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "rag_metrics.json").write_text(json.dumps(results, indent=2))
    print("\nMetrics saved to results/rag_metrics.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="retrieve and save context for every sample row, print an example prompt, no LLM calls")
    parser.add_argument("--restart", action="store_true", help="discard saved predictions and start over")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = utils.path_dataset()
    sample_path = data_dir / "llm_eval_sample.csv"
    if not sample_path.is_file():
        print("datasets/llm_eval_sample.csv is missing. Run llm_classifier.py first so both use the same rows.")
        return 1
    sample = pd.read_csv(sample_path)

    corpus, test_offset = build_corpus()
    vecs = load_or_embed(corpus)
    index = build_index(vecs)
    retrievals = retrieve_for_sample(sample, corpus, test_offset, index, vecs)
    n_fallback = sum(not r for r in retrievals)
    print(f"Retrieved context for {len(sample)} rows: {n_fallback} with no earlier relevant headline "
          f"(fallback), mean {np.mean([len(r) for r in retrievals]):.2f} headlines per row")

    if args.dry_run:
        out = sample[["row_id", "date", "symbol", "headline"]].copy()
        out["n_retrieved"] = [len(r) for r in retrievals]
        out["retrieved"] = [json.dumps(r) for r in retrievals]
        out.to_csv(data_dir / "rag_retrievals.csv", index=False)
        print("Saved retrievals to datasets/rag_retrievals.csv. Example prompt:\n")
        first = next((i for i, r in enumerate(retrievals) if r), 0)
        for message in build_messages(str(sample.at[first, "symbol"]), str(sample.at[first, "headline"]),
                                      retrievals[first]):
            print(f"--- {message['role']} ---\n{message['content']}\n")
        return 0

    api_key = os.getenv("NRP_KEY", "").strip()
    if not api_key:
        print("NRP_KEY is missing. Run this script in the terminal where you exported your key.")
        return 1
    try:
        predictions = classify_sample(sample, retrievals, api_key, data_dir / "rag_predictions.csv", args.restart)
    except PermissionError as error:
        print(error)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run again to resume from the saved predictions.")
        return 130
    report(predictions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
