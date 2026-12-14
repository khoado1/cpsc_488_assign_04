"""Part 3, step 1b: build the article table for the knowledge graph from the picks.

Reads the picked headlines from a CSV with columns date, symbol, headline
(kg/picks.csv, written by kg/create_picks.py; kg/picks_manual.csv holds the
original 16 hand-picked Gilead / Kite Pharma headlines). For each pick it
checks the headline exists in train/validation/test.csv, looks up its IIS score
and split, finds its URL/publisher in datasets/news.csv, and writes
kg/selected_articles.csv, which the later Part 3 steps read.

Run from the project folder as a module, so `import utils` finds the
project's utils.py.

Usage:
    python -m kg.select_articles                            # kg/picks.csv
    python -m kg.select_articles --picks kg/picks_manual.csv
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

import utils

ROOT = Path(__file__).resolve().parent.parent

KG_DIR = Path(__file__).resolve().parent


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def find_source(
    news: pd.DataFrame, symbol: str, date: str, headline: str
) -> tuple[str, str]:
    """Return (url, publisher) for a headline from the joined news.csv row.

    news.csv joins a company-day's headlines, URLs and publishers with " || ".
    URLs end in a slug of the headline, so match on that; publishers line up
    with headlines only when the day's lists have equal length.
    """
    row = news.loc[(news["symbol"] == symbol) & (news["date"] == date)]
    if row.empty:
        return "", ""
    heads = row.iloc[0]["headline"].split(" || ")
    urls = str(row.iloc[0]["URL"]).split(" || ")
    pubs = str(row.iloc[0]["publisher"]).split(" || ")
    key = slug(headline)[:40]
    url = next((u for u in urls if key and key[:30] in u.lower()), "")
    if not url and len(urls) == len(heads) and headline in heads:
        url = urls[heads.index(headline)]
    pub = (
        pubs[heads.index(headline)]
        if len(pubs) == len(heads) and headline in heads
        else ""
    )
    return url, pub


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--picks",
        type=Path,
        default=KG_DIR / "picks.csv",
        help="CSV of picks with date, symbol, headline (default kg/picks.csv)",
    )
    parser.add_argument("--output", type=Path, default=KG_DIR / "selected_articles.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.picks.is_file():
        print(
            f"{args.picks} not found. Run kg/create_picks.py first, or pass --picks kg/picks_manual.csv."
        )
        return 1
    picks = pd.read_csv(args.picks)
    missing = {"date", "symbol", "headline"} - set(picks.columns)
    if missing:
        print(f"{args.picks.name} is missing columns: {', '.join(sorted(missing))}")
        return 1

    data_dir = utils.path_dataset()
    splits = []
    for name in ("train", "validation", "test"):
        df = pd.read_csv(data_dir / f"{name}.csv")
        splits.append(df.assign(split=name))
    data = pd.concat(splits, ignore_index=True)
    symbols = set(picks["symbol"])
    news = pd.read_csv(
        data_dir / "news.csv",
        usecols=["date", "symbol", "headline", "URL", "publisher"],
    )
    news = news.loc[news["symbol"].isin(symbols)]

    records = []
    for i, pick in enumerate(picks.itertuples(index=False), start=1):
        date, symbol, headline = str(pick.date), str(pick.symbol), str(pick.headline)
        match = data.loc[
            (data["symbol"] == symbol)
            & (data["date"] == date)
            & (data["headline"] == headline)
        ]
        if match.empty:
            raise ValueError(
                f"Pick not found in the splits: {symbol} {date} {headline}"
            )
        url, publisher = find_source(news, symbol, date, headline)
        records.append(
            {
                "news_id": f"N{i:02d}",
                "date": date,
                "symbol": symbol,
                "headline": headline,
                "IIS": int(match.iloc[0]["IIS"]),
                "split": match.iloc[0]["split"],
                "url": url,
                "publisher": publisher,
            }
        )

    out = pd.DataFrame(records)
    out.to_csv(args.output, index=False)
    print(out[["news_id", "date", "IIS", "split", "headline"]].to_string(index=False))
    print(
        f"\n{len(out)} articles from {args.picks.name} saved to {args.output.relative_to(ROOT)}; "
        f"{(out['url'] != '').sum()} with a URL"
    )
    print("IIS counts:", out["IIS"].value_counts().sort_index().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
