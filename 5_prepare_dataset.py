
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

def select_top_companies(news_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Keep headlines for the top_n symbols by individual headline count."""
    if top_n < 1:
        raise ValueError("top_n must be positive")

    top_counts = news_df["symbol"].value_counts().head(top_n)
    print("Headline counts by company:")
    print(top_counts.to_string())
    return news_df.loc[news_df["symbol"].isin(top_counts.index)].copy()


def match_impacts(news_df: pd.DataFrame, impacts_df: pd.DataFrame) -> pd.DataFrame:
    """
    Match the news headlines with their corresponding impacts.

    Args:
        news_df (pd.DataFrame): The dataset containing news headlines.
        impacts_df (pd.DataFrame): The dataset containing impacts.

    Returns:
        pd.DataFrame: The dataset with matched impacts.
    """
    news = news_df[["date", "symbol", "headline"]].copy()
    impacts = impacts_df[["date", "symbol", "IIS"]].copy()
    news["date"] = pd.to_datetime(news["date"]).dt.normalize()
    impacts["date"] = pd.to_datetime(impacts["date"]).dt.normalize()

    # Multiple headlines can share one company-day impact score.
    merged_df = news.merge(
        impacts, on=["date", "symbol"], how="left", validate="many_to_one"
    )
    missing = merged_df["IIS"].isna()
    print(f"Headlines without an IIS score: {missing.sum():,} of {len(news):,}")
    matched = merged_df.loc[~missing].copy()
    missing_symbols = set(news["symbol"]) - set(matched["symbol"])
    if missing_symbols:
        print(f"Warning: no matched headlines for {', '.join(sorted(missing_symbols))}")

    scores = pd.to_numeric(matched["IIS"])
    if not scores.isin(range(-3, 4)).all():
        raise ValueError("IIS scores must be integers from -3 to 3")
    matched["IIS"] = scores.astype(int)
    return matched.sort_values(["date", "symbol"], ignore_index=True)


def split_dataset(
    df: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by unique news dates, keeping three-day IIS windows within each split."""
    if not (0 < train_ratio < train_ratio + validation_ratio < 1):
        raise ValueError("Training, validation and test shares must all be positive")

    news = df.sort_values("date", kind="stable")
    dates = pd.DatetimeIndex(news["date"]).normalize()
    calendar = trading_dates.normalize().dropna().unique().sort_values()
    positions = calendar.get_indexer(dates)
    if (positions < 0).any():
        raise ValueError("Some news dates are missing from the trading calendar")

    # Choose boundaries by news date so all headlines on a date stay together.
    unique_days = pd.Index(positions).unique()
    train_end = int(len(unique_days) * train_ratio)
    validation_end = int(len(unique_days) * (train_ratio + validation_ratio))
    if not 0 < train_end < validation_end < len(unique_days):
        raise ValueError("Too few distinct news dates for the requested split")
    validation_start = unique_days[train_end]
    test_start = unique_days[validation_end]

    # IIS uses the event day and the next two trading days, including days without news.
    window_end = positions + 2
    train = news.loc[window_end < validation_start]
    validation = news.loc[(positions >= validation_start) & (window_end < test_start)]
    test = news.loc[(positions >= test_start) & (window_end < len(calendar))]
    if train.empty or validation.empty or test.empty:
        raise ValueError("Too few complete three-day windows for all three splits")

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def print_statistics(df: pd.DataFrame, name: str) -> None:
    """Print split coverage and the distribution of all seven impact scores."""
    print(f"\nDataset: {name}")
    print(f"Unique companies: {df['symbol'].nunique()}")
    print(f"Total observations: {len(df):,}")
    print(f"Dates: {df['date'].min().date()} to {df['date'].max().date()}")
    print("Missing values by column:")
    print(df.isna().sum().to_string())

    counts = df["IIS"].value_counts().reindex(range(-3, 4), fill_value=0)
    print("IIS    Count    Share")
    for score, count in counts.items():
        share = count / len(df) if len(df) else 0
        print(f"{score:3d}  {count:7,}  {share:7.2%}")


def save_datasets(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path
) -> None:

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    validation_df.to_csv(output_dir / "validation.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)


def main() -> int:
    data_dir = Path(__file__).resolve().parent / "datasets"
    news_df = load_dataset(data_dir / "news.csv")
    impact_df = load_dataset(data_dir / "historical_impacts_values.csv")

    processed_news_df = expand_headlines(news_df)
    top_companies_df = select_top_companies(processed_news_df)
    matched_impact_df = match_impacts(top_companies_df, impact_df)

    # Include trading days even when none of the selected companies had news.
    trading_dates = pd.DatetimeIndex(
        pd.to_datetime(impact_df["date"]).unique()
    ).sort_values()
    train_df, validation_df, test_df = split_dataset(matched_impact_df, trading_dates)

    print_statistics(train_df, "Training")
    print_statistics(validation_df, "Validation")
    print_statistics(test_df, "Testing")
    save_datasets(train_df, validation_df, test_df, data_dir)
    print(f"Saved train.csv, validation.csv and test.csv in {data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
