from collections.abc import Iterable
from copy import deepcopy
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from torch import nn

from utils import evaluate_predictions, load_datasets


class MLPClassifier(nn.Module):

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dims: Iterable[int] = (128, 64),
    ) -> None:
        super().__init__()
        dims = [in_features, *hidden_dims, num_classes]
        blocks: list[nn.Module] = []

        for idx in range(len(dims) - 2):
            blocks.append(nn.Linear(dims[idx], dims[idx + 1]))
            blocks.append(nn.ReLU())
            blocks.append(nn.Dropout(p=0.1))

        blocks.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def vectorize_headlines(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[csr_matrix, csr_matrix, csr_matrix]:
    """Return sparse TF-IDF matrices in training, validation and test order."""

    # Learn vocabulary and inverse document frequencies from training headlines only.
    vectorizer = TfidfVectorizer()
    X_train = csr_matrix(vectorizer.fit_transform(train_df["headline"]), dtype=np.float32)
    X_validation = csr_matrix(vectorizer.transform(validation_df["headline"]), dtype=np.float32)
    X_test = csr_matrix(vectorizer.transform(test_df["headline"]), dtype=np.float32)

    return X_train, X_validation, X_test


@torch.inference_mode()
def predict(model: MLPClassifier, X: csr_matrix, batch_size: int = 64) -> np.ndarray:
    """Decode class indices back to IIS scores without densifying all rows."""
    model.eval()
    predictions = []
    rows, _ = cast(tuple[int, int], X.shape)
    for start in range(0, rows, batch_size):
        batch = torch.as_tensor(X[start : start + batch_size].toarray(), dtype=torch.float32)
        predictions.append(model(batch).argmax(dim=1).numpy() - 3)
    return np.concatenate(predictions)


def train_model(
    X_train: csr_matrix,
    y_train: np.ndarray,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    seed: int = 42,
    validation: tuple[csr_matrix, np.ndarray] | None = None,
) -> MLPClassifier:
    """Train the seven-class MLP using one dense batch at a time."""
    n_rows, n_features = cast(tuple[int, int], X_train.shape)
    if not n_rows or y_train.shape != (n_rows,):
        raise ValueError("Expected one IIS label per training headline")
    if not np.isin(y_train, np.arange(-3, 4)).all():
        raise ValueError("IIS labels must be integers from -3 to 3")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MLPClassifier(in_features=n_features, num_classes=7)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    # CrossEntropyLoss expects class indices 0 through 6.
    labels = torch.tensor(y_train, dtype=torch.long) + 3

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(n_rows)
        total_loss = 0.0
        for start in range(0, n_rows, batch_size):
            indices = order[start : start + batch_size]
            features = torch.as_tensor(X_train[indices].toarray(), dtype=torch.float32)
            optimizer.zero_grad()
            loss = criterion(model(features), labels[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)

        status = f"Epoch {epoch + 1}/{epochs} | Training loss: {total_loss / n_rows:.4f}"
        if validation is not None:
            X_val, y_val = validation
            metrics = evaluate_predictions(y_val, predict(model, X_val, batch_size))
            f1 = metrics["macro_f1"]
            status += f" | Validation macro-F1: {f1:.5f}"
            if f1 > best_f1:
                best_state = deepcopy(model.state_dict())
                best_epoch, best_f1 = epoch + 1, f1
        print(status)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Selected epoch {best_epoch} by validation macro-F1 ({best_f1:.5f})")
    return model


def main() -> None:
    root = Path(__file__).resolve().parent
    train, validation, test = load_datasets(root / "datasets")
    X_train, X_val, X_test = vectorize_headlines(train, validation, test)
    print(f"TF-IDF shapes: {X_train.shape}, {X_val.shape}, {X_test.shape}")
    model = train_model(
        X_train, train["IIS"].to_numpy(),
        validation=(X_val, validation["IIS"].to_numpy()),
    )
    y_test = test["IIS"].to_numpy()
    test_pred = predict(model, X_test)
    output = {"test": evaluate_predictions(y_test, test_pred)}
    print_metrics(f"TF-IDF test results ({len(y_test)} headlines)", output["test"])

    # Score the same rows the LLM classified, for the Part 1/2 comparison.
    sample_path = root / "datasets" / "llm_eval_sample.csv"
    if sample_path.is_file():
        sample = pd.read_csv(sample_path)
        idx = sample["row_id"].to_numpy()
        if not np.array_equal(y_test[idx], sample["IIS"].to_numpy()):
            raise ValueError("llm_eval_sample.csv no longer matches test.csv; rerun the LLM sampling")
        output["llm_sample"] = evaluate_predictions(y_test[idx], test_pred[idx])
        print_metrics(f"TF-IDF on the LLM evaluation sample ({len(idx)} headlines)", output["llm_sample"])

    results = root / "results"
    results.mkdir(exist_ok=True)
    (results / "tfidf_metrics.json").write_text(json.dumps(output, indent=2) + "\n")


def print_metrics(title: str, metrics: dict) -> None:
    print(title)
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        print(f"{key}: {metrics[key]:.4%}")
    print("Confusion matrix (rows actual, columns predicted, IIS -3 through 3)")
    print(np.array(metrics["confusion_matrix"]))


if __name__ == "__main__":
    main()
