"""News data helpers shared by 5_prepare_dataset.py and top_companies.py.

Loading news.csv, splitting each company-day's joined headlines back into one
row per headline, and picking the companies with the most headlines. Kept
separate from common.py so data preparation doesn't need to import torch.
"""

from pathlib import Path

import pandas as pd


def load_dataset(filePath: Path) -> pd.DataFrame:
    """
    Load the file dataset

    Args:
        filePath (Path): Path to the dataset file.

    Returns:
        pd.DataFrame: Loaded dataset as a pandas DataFrame.
    """
    if not filePath.is_file():
        raise ValueError(f"File not found: {filePath}")

    try:
        df = pd.read_csv(filePath)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise ValueError(f"Cannot read the file: {filePath}. Error: {e}")
    return df


def expand_headlines(news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand the headlines in the dataset.

    Args:
        news_df (pd.DataFrame): The input dataset containing news headlines.

    Returns:
        pd.DataFrame: The dataset with expanded headlines.
    """
    processed_df = news_df[["date", "symbol", "headline"]].dropna().copy()
    processed_df["date"] = pd.to_datetime(processed_df["date"])

    # Reverse the company-day grouping performed by join_unique in 0_Data_Prep.py.
    processed_df["headline"] = processed_df["headline"].str.split(" || ", regex=False)
    processed_df = processed_df.explode("headline", ignore_index=True)
    processed_df["headline"] = processed_df["headline"].str.strip()
    processed_df = processed_df.loc[processed_df["headline"].ne("")]
    return processed_df.drop_duplicates(ignore_index=True)


def count_headlines(news_df: pd.DataFrame) -> pd.Series:
    """Headlines per symbol, most first; ties broken alphabetically so reruns match."""
    counts = news_df["symbol"].value_counts()
    order = sorted(counts.index, key=lambda s: (-counts[s], s))
    return counts.loc[order]


def top_companies(news_df: pd.DataFrame, top_n: int = 10) -> pd.Series:
    """Headline counts for the top_n symbols, most first.

    Warns when companies are tied at the cutoff, since only the alphabetically
    first of them are kept.
    """
    if top_n < 1:
        raise ValueError("top_n must be positive")
    counts = count_headlines(news_df)
    if len(counts) > top_n and counts.iloc[top_n - 1] == counts.iloc[top_n]:
        tied = counts[counts == counts.iloc[top_n - 1]].index.tolist()
        print(
            f"Warning: tie at the cutoff ({counts.iloc[top_n - 1]} headlines): {', '.join(tied)}. "
            "Kept the alphabetically first."
        )
    return counts.head(top_n)
