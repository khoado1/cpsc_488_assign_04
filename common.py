"""Shared pieces for the classifiers.

Sequence models (lstm_classifier.py, transformer_classifier.py): data prep,
vocabulary, training loop and evaluation. LLM classifiers (llm_classifier.py,
rag_classifier.py): the gpt-oss request, answer parsing and retries.

Both models use the same data, vocabulary, encoding, training loop and
evaluation, so their results are directly comparable. Only the model differs.
"""

import json
import re
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import utils

COLUMN = "headline"
LABEL = "IIS"
PAD, UNK = 0, 1  # PAD must match padding_idx=0 in the embedding layer
MIN_FREQ = 2  # drop words seen only once in training (typos, rare names)
MAX_LEN = 32  # headlines are padded or cut to this many tokens
N_CLASSES = len(utils.IIS_LABELS)  # 7
SEED = 42

# LLM settings shared by llm_classifier.py and rag_classifier.py (report these).
MODEL = "gpt-oss"
API_URL = "https://ellm.nrp-nautilus.io/v1/chat/completions"
TEMPERATURE = 0
TIMEOUT_SECONDS = 120
MAX_ATTEMPTS = 3


# ---------------------------------------------------------------- steps 1-3


def build_vocab(
    train_tokens: list[list[str]], min_freq: int = MIN_FREQ
) -> dict[str, int]:
    """Map each training word seen at least min_freq times to an ID.

    Only the training split is counted, so validation and test words do not
    leak into training; unseen words become <unk>.
    """
    counts = Counter(tok for toks in train_tokens for tok in toks)
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for word, count in counts.most_common():
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(
    tokens: list[str], vocab: dict[str, int], max_len: int = MAX_LEN
) -> list[int]:
    """Convert tokens to IDs, then pad or cut to max_len."""
    ids = [vocab.get(tok, UNK) for tok in tokens][:max_len]
    return ids + [PAD] * (max_len - len(ids))


def prepare_data() -> dict:
    """Steps 1-3: load the splits, tokenize, build the vocabulary and encode.

    Returns a dict with vocab, X_train/X_val/X_test (word-ID tensors) and
    y_train/y_val/y_test (IIS scores -3..3).
    """
    # Step 1: load the same chronological splits used by the TF-IDF baseline.
    train_df, val_df, test_df = utils.load_datasets(utils.path_dataset())

    # Step 2: tokenize.
    train_tokens = [utils.tokenize(h) for h in train_df[COLUMN]]
    val_tokens = [utils.tokenize(h) for h in val_df[COLUMN]]
    test_tokens = [utils.tokenize(h) for h in test_df[COLUMN]]

    # Step 3: vocabulary and fixed-length encoding.
    vocab = build_vocab(train_tokens)
    print(f"Vocab size: {len(vocab)}")
    lengths = [len(t) for t in train_tokens]
    print("Length 50/90/95/99th pct:", np.percentile(lengths, [50, 90, 95, 99]))

    data = {
        "vocab": vocab,
        "X_train": torch.tensor([encode(t, vocab) for t in train_tokens]),
        "X_val": torch.tensor([encode(t, vocab) for t in val_tokens]),
        "X_test": torch.tensor([encode(t, vocab) for t in test_tokens]),
        "y_train": train_df[LABEL].to_numpy(),
        "y_val": val_df[LABEL].to_numpy(),
        "y_test": test_df[LABEL].to_numpy(),
    }
    print(
        f"Encoded shapes: train {tuple(data['X_train'].shape)}, "
        f"validation {tuple(data['X_val'].shape)}, test {tuple(data['X_test'].shape)}"
    )
    return data


# ------------------------------------------------------------------- step 5


def class_weights(y: np.ndarray) -> torch.Tensor:
    """Balanced weights n / (k * count) so rare IIS scores count as much as 0."""
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    weights = len(y) / (N_CLASSES * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch_size: int = 512) -> np.ndarray:
    """Return predicted IIS scores (-3..3)."""
    model.eval()
    preds = [
        model(X[i : i + batch_size]).argmax(dim=1) for i in range(0, len(X), batch_size)
    ]
    return torch.cat(preds).numpy() - 3


def train(
    model: nn.Module,
    data: dict,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    seed: int = SEED,
) -> tuple[int, float]:
    """Train with class-weighted cross-entropy and Adam.

    Keeps the weights from the epoch with the best validation macro-F1.
    Returns (best_epoch, best_validation_macro_f1).
    """
    X_train, y_train = data["X_train"], data["y_train"]
    labels = torch.tensor(y_train + 3, dtype=torch.long)  # -3..3 becomes 0..6
    loader = DataLoader(
        TensorDataset(X_train, labels),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train + 3))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_f1, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        val_f1 = utils.evaluate_predictions(
            data["y_val"], predict(model, data["X_val"])
        )["macro_f1"]
        print(
            f"Epoch {epoch:2d}/{epochs} | train loss {total / len(X_train):.4f} | val macro-F1 {val_f1:.4f}"
        )
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("No training epoch completed")
    model.load_state_dict(best_state)
    print(f"Selected epoch {best_epoch} by validation macro-F1 ({best_f1:.4f})")
    return best_epoch, best_f1


# ------------------------------------------------------------------- step 6


def print_metrics(title: str, metrics: dict) -> None:
    print(f"\n=== {title} ===")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        print(f"{key}: {metrics[key]:.4f}")
    print("Confusion matrix (rows = actual, columns = predicted, IIS -3..3):")
    print(np.array(metrics["confusion_matrix"]))


def evaluate_and_save(model: nn.Module, data: dict, name: str, settings: dict) -> dict:
    """Score the full test set and the LLM evaluation sample, then save
    everything to results/<name>_metrics.json.
    """
    title = name.upper() if name == "lstm" else name.capitalize()
    y_test = data["y_test"]
    test_pred = predict(model, data["X_test"])
    results = {"test": utils.evaluate_predictions(y_test, test_pred)}
    print_metrics(f"{title}, full test set ({len(y_test)} headlines)", results["test"])

    # The same rows the LLM classified, for the Part 2 comparison.
    sample_path = utils.path_dataset() / "llm_eval_sample.csv"
    if sample_path.is_file():
        sample = pd.read_csv(sample_path)
        idx = sample["row_id"].to_numpy()
        if not np.array_equal(y_test[idx], sample[LABEL].to_numpy()):
            raise ValueError(
                "llm_eval_sample.csv no longer matches test.csv; rerun the LLM sampling"
            )
        results["llm_sample"] = utils.evaluate_predictions(y_test[idx], test_pred[idx])
        print_metrics(
            f"{title}, LLM evaluation sample ({len(idx)} headlines)",
            results["llm_sample"],
        )
    else:
        print(f"\n{sample_path.name} not found; skipping the LLM-sample comparison.")

    results["settings"] = {
        "vocab_size": len(data["vocab"]),
        "max_len": MAX_LEN,
        "min_freq": MIN_FREQ,
        "seed": SEED,
        **settings,
    }
    out_dir = utils.path_dataset().parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nMetrics saved to results/{name}_metrics.json")
    return results


# ------------------------------------------------------------ LLM requests


class LLMError(RuntimeError):
    """The LLM could not be reached or did not return a usable answer."""


def parse_score(answer: str | None) -> int:
    """Extract a valid IIS from the model's reply or raise LLMError.

    Accepts plain JSON as well as JSON wrapped in ```json fences or text.
    """
    if not answer:
        raise LLMError("empty answer")
    match = re.search(r"\{.*?\}", answer, re.DOTALL)
    if match is None:
        raise LLMError(f"no JSON object in answer: {answer[:80]!r}")
    try:
        score = json.loads(match.group(0))["score"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise LLMError(f"unreadable JSON: {match.group(0)[:80]!r}") from error
    # bool is a subclass of int, so reject it explicitly.
    if (
        isinstance(score, bool)
        or not isinstance(score, int)
        or score not in utils.IIS_LABELS
    ):
        raise LLMError(f"score out of range: {score!r}")
    return score


def parse_json(answer: str | None):
    """Extract the first JSON array or object from the model's reply or raise LLMError.

    Accepts plain JSON as well as JSON wrapped in ```json fences or text.
    """
    if not answer:
        raise LLMError("empty answer")
    match = re.search(r"(\[.*\]|\{.*\})", answer, re.DOTALL)
    if match is None:
        raise LLMError(f"no JSON in answer: {answer[:80]!r}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise LLMError(f"unreadable JSON: {match.group(0)[:80]!r}") from error


def request_parsed(
    messages: list[dict],
    api_key: str,
    parse: Callable[[str | None], Any],
    session: requests.Session | None = None,
) -> Any:
    """Send chat messages to gpt-oss and return parse(answer), retrying on errors.

    parse should raise LLMError (or ValueError/KeyError/TypeError) for an
    unusable answer; that attempt is then retried. Raises PermissionError if
    the key is rejected (stop the run) and LLMError after MAX_ATTEMPTS failed
    attempts.
    """
    http = session or requests
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": TEMPERATURE}

    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = http.post(
                API_URL, headers=headers, json=payload, timeout=TIMEOUT_SECONDS
            )
            if response.status_code in (401, 403):
                # A bad key will not fix itself; stop the whole run.
                raise PermissionError(
                    f"Nautilus returned HTTP {response.status_code}. Check NRP_KEY and model access."
                )
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
            return parse(answer)
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            LLMError,
        ) as error:
            last_error = error
            if attempt < MAX_ATTEMPTS:
                time.sleep(2**attempt)
    raise LLMError(f"failed after {MAX_ATTEMPTS} attempts: {last_error}")


def request_score(
    messages: list[dict], api_key: str, session: requests.Session | None = None
) -> int:
    """Send chat messages to gpt-oss and return the IIS it predicts, retrying on errors.

    Raises PermissionError if the key is rejected (stop the run) and LLMError
    after MAX_ATTEMPTS failed attempts (record the row as failed).
    """
    return request_parsed(messages, api_key, parse_score, session)


def request_json(
    messages: list[dict], api_key: str, session: requests.Session | None = None
) -> Any:
    """Send chat messages to gpt-oss and return the JSON it answers with, retrying on errors."""
    return request_parsed(messages, api_key, parse_json, session)
