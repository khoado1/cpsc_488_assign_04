"""Part 3, step 3a: ask gpt-oss which company relations each headline states.

The picks (kg/picks.csv) already give, per headline, the event type and the
companies and products it names. What they do not give is how those entities
relate to each other. This script asks gpt-oss, one headline at a time, for
three relations from the ontology:

    develops      Company -> ProductOrService   "Kite's KTE-X19"
    subsidiaryOf  Company -> Company            "Gilead Subsidiary Kite", "Gilead's Kite"
    acquired      Company -> Company            "Gilead's Purchase Of Kite Pharma"

Answers are cached in kg/relations.csv (one row per relation, plus an empty
row for a headline with none), so re-running only asks about new headlines.
kg/build_graph.py turns them into triples.

Run from the project folder (NRP_KEY must be set):
    python -m kg.extract_relations            # ask only about new headlines
    python -m kg.extract_relations --redo     # ask again about every headline
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import requests

import common

KG_DIR = Path(__file__).resolve().parent
RELATIONS = ("develops", "subsidiaryOf", "acquired")
COLUMNS = ["news_id", "headline", "subject", "predicate", "object"]

SYSTEM_PROMPT = """You extract facts from one financial news headline for a knowledge graph.

Return only relations of these three kinds, and only when the headline states
them or they follow directly from its wording:
  develops      subject = company, object = product or therapy it develops or sells
                ("Kite's KTE-X19", "Kite announces FDA approval for Yescarta")
  subsidiaryOf  subject = company, object = the company that owns it
                ("Gilead Subsidiary Kite", "Gilead's Kite", "Kite is a Gilead company")
  acquired      subject = buyer company, object = company it bought or agreed to buy
                (whole companies only, not facilities, assets or products)

Use the entity names exactly as given in the lists when they refer to the
same thing. Do not use outside knowledge: if the headline does not say it,
leave it out. An empty list is a valid answer.

Answer with JSON only:
{"relations": [{"subject": "...", "relation": "develops|subsidiaryOf|acquired", "object": "..."}]}"""


def build_messages(headline: str, companies: list[str], products: list[str]) -> list:
    user = (
        f"Headline: {headline}\n"
        f"Companies named: {', '.join(companies) or 'none'}\n"
        f"Products named: {', '.join(products) or 'none'}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_relations(answer: str | None) -> list[dict]:
    """Return the valid relations in the model's JSON answer (raises LLMError if unreadable)."""
    data = common.parse_json(answer)
    if isinstance(data, dict):
        data = data.get("relations", [])
    if not isinstance(data, list):
        raise common.LLMError(f"expected a list of relations: {str(data)[:80]!r}")
    relations = []
    for item in data:
        if not isinstance(item, dict):
            continue
        subject = str(item.get("subject", "")).strip()
        relation = str(item.get("relation", "")).strip()
        obj = str(item.get("object", "")).strip()
        if subject and obj and relation in RELATIONS and subject != obj:
            relations.append({"subject": subject, "predicate": relation, "object": obj})
    return relations


def load_inputs(articles_path: Path, picks_path: Path) -> pd.DataFrame:
    """Join selected_articles (news_id, headline) with the picks' entity lists."""
    articles = pd.read_csv(articles_path)
    picks = pd.read_csv(picks_path)
    if len(articles) != len(picks):
        raise SystemExit(
            f"{articles_path.name} has {len(articles)} rows but {picks_path.name} has "
            f"{len(picks)}. Re-run python -m kg.select_articles first."
        )
    # select_articles writes the picks in the same order, so join by position
    # and check the headlines agree.
    articles["companies"] = picks["companies"].map(json.loads).to_numpy()
    articles["products"] = picks["products"].map(json.loads).to_numpy()
    mismatch = articles["headline"].to_numpy() != picks["headline"].to_numpy()
    if mismatch.any():
        raise SystemExit(
            "selected_articles.csv and picks.csv list different headlines."
        )
    return articles


def extract(articles: pd.DataFrame, cache_path: Path, redo: bool) -> pd.DataFrame:
    cached = (
        pd.read_csv(cache_path, keep_default_na=False)
        if cache_path.exists() and not redo
        else pd.DataFrame(columns=COLUMNS)
    )
    done = set(cached["headline"])
    todo = articles[~articles["headline"].isin(done)]
    print(
        f"{len(articles)} headlines, {len(articles) - len(todo)} cached, asking about {len(todo)}"
    )
    if todo.empty:
        return cached

    api_key = os.getenv("NRP_KEY", "").strip()
    if not api_key:
        raise SystemExit("NRP_KEY is missing. Run: source ~/.nrp_env")

    rows = []
    with requests.Session() as session:
        for _, article in todo.iterrows():
            messages = build_messages(
                article["headline"], article["companies"], article["products"]
            )
            relations = common.request_parsed(
                messages, api_key, parse_relations, session
            )
            base = {"news_id": article["news_id"], "headline": article["headline"]}
            if not relations:
                # Remember that this headline was asked about and had none.
                rows.append({**base, "subject": "", "predicate": "", "object": ""})
            for rel in relations:
                rows.append({**base, **rel})
            shown = "; ".join(
                f"{r['subject']} {r['predicate']} {r['object']}" for r in relations
            )
            print(f"  {article['news_id']}: {shown or '(none)'}")

    # Keep cached rows only for headlines that are still selected.
    cached = cached[cached["headline"].isin(set(articles["headline"]))]
    result = pd.concat([cached, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
    # Re-number from the current articles file in case the picks changed order.
    result["news_id"] = result["headline"].map(
        dict(zip(articles["headline"], articles["news_id"]))
    )
    return result.sort_values("news_id", kind="stable").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--articles", type=Path, default=KG_DIR / "selected_articles.csv"
    )
    parser.add_argument("--picks", type=Path, default=KG_DIR / "picks.csv")
    parser.add_argument("--out", type=Path, default=KG_DIR / "relations.csv")
    parser.add_argument(
        "--redo",
        action="store_true",
        help="ignore the cache and ask about every headline",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    articles = load_inputs(args.articles, args.picks)
    relations = extract(articles, args.out, args.redo)
    relations.to_csv(args.out, index=False)
    n = int((relations["predicate"] != "").sum())
    print(f"{n} relations -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
