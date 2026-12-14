"""Find the companies with the most news headlines (default: top 10).

Uses the same functions as 5_prepare_dataset.py (from news_data.py), so both
scripts always pick the same companies:
  1. Load news.csv (one row per company-day, headlines joined with " || ").
  2. Split each row back into individual headlines and drop exact duplicates
     (news_data.expand_headlines).
  3. Count headlines per symbol and keep the top N (ties at the cutoff are
     reported so a different data file can't silently change the pick).
  4. Optionally count how many of those headlines have an IIS score in
     historical_impacts_values.csv (these are the rows that reach train/
     validation/test).
  5. Print the table and save it to datasets/top_companies.csv.

Usage:
    python top_companies.py                              # datasets/news.csv, top 10
    python top_companies.py --top-n 5
    python top_companies.py --news other/news.csv --impacts other/impacts.csv --output other/top.csv
"""

import argparse
from pathlib import Path
import sys

import pandas as pd

import news_data
import utils


def build_table(news_df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Rank, symbol, headline count and share of all headlines for the top_n."""
    top = news_data.top_companies(news_df, top_n)
    table = top.rename_axis("symbol").reset_index(name="headlines")
    table.insert(0, "rank", range(1, len(table) + 1))
    table["share_of_all_headlines"] = (table["headlines"] / len(news_df)).round(4)
    return table


def add_matched_counts(
    table: pd.DataFrame, news_df: pd.DataFrame, impacts_path: Path
) -> pd.DataFrame:
    """Count headlines that have an IIS score for their company-day."""
    impacts = news_data.load_dataset(impacts_path)[["date", "symbol", "IIS"]].dropna()
    impacts["date"] = pd.to_datetime(impacts["date"]).dt.normalize()
    news = news_df.loc[
        news_df["symbol"].isin(table["symbol"]), ["date", "symbol"]
    ].copy()
    news["date"] = pd.to_datetime(news["date"]).dt.normalize()
    matched = news.merge(
        impacts[["date", "symbol"]].drop_duplicates(), on=["date", "symbol"]
    )
    table["with_IIS"] = (
        table["symbol"].map(matched["symbol"].value_counts()).fillna(0).astype(int)
    )
    return table


def parse_args() -> argparse.Namespace:
    data_dir = utils.path_dataset()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--news",
        type=Path,
        default=data_dir / "news.csv",
        help="news file (default datasets/news.csv)",
    )
    parser.add_argument(
        "--impacts",
        type=Path,
        default=data_dir / "historical_impacts_values.csv",
        help="impact file for the with_IIS column; skipped if missing",
    )
    parser.add_argument(
        "--top-n", type=int, default=10, help="how many companies to keep (default 10)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=data_dir / "top_companies.csv",
        help="where to save the table",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    news_df = news_data.expand_headlines(news_data.load_dataset(args.news))
    print(
        f"{len(news_df):,} headlines for {news_df['symbol'].nunique():,} companies in {args.news.name}"
    )

    table = build_table(news_df, args.top_n)
    if args.impacts.is_file():
        table = add_matched_counts(table, news_df, args.impacts)
    else:
        print(f"{args.impacts.name} not found; skipping the with_IIS column.")

    print(f"\nTop {len(table)} companies by headline count:")
    print(table.to_string(index=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"\nSaved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
