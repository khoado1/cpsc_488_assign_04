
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
    """
    return news_df