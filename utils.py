from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import re

IIS_LABELS = list(range(-3, 4))


TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text) -> list[str]:
    """Lowercase a headline and split it into word tokens.

    Punctuation is dropped; numbers and apostrophes are kept. A missing
    headline (NaN) gives an empty list instead of crashing.
    """
    if not isinstance(text, str):
        return []
    return TOKEN_RE.findall(text.lower())


def path_dataset() -> Path:
    """Return the datasets/ folder next to this file."""
    return Path(__file__).resolve().parent / "datasets"

def path_results() -> Path:
    """Return the results/ folder next to this file."""
    return Path(__file__).resolve().parent / "results"

def load_and_validate_csv(filepath, schema):
    df = pd.read_csv(filepath)
    schema.validate(df, lazy=True)
    return df

def load_datasets(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the dataset from CSV files.

    Args:
        data_dir (Path): Directory containing the dataset files.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Loaded datasets as pandas DataFrames.
    """
    return pd.read_csv(data_dir / "train.csv", parse_dates=["date"]), \
        pd.read_csv(data_dir / "validation.csv", parse_dates=["date"]), \
        pd.read_csv(data_dir / "test.csv", parse_dates=["date"])


def evaluate_predictions(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Score all seven IIS categories. Matrix rows are actual, columns predicted."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.ndim != 1 or not actual.size or actual.shape != predicted.shape:
        raise ValueError("Provide one prediction per labeled headline")
    if not np.isin(actual, IIS_LABELS).all() or not np.isin(predicted, IIS_LABELS).all():
        raise ValueError("Expected IIS scores from -3 through 3")

    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=IIS_LABELS, average="macro",
        # sklearn accepts 0, but its inferred annotation only allows strings.
        zero_division=0,  # pyright: ignore[reportArgumentType]
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "labels": IIS_LABELS,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=IIS_LABELS).tolist(),
    }
