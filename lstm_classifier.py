"""Part 1.1: classify financial news headlines by market impact (IIS) with an LSTM.

Steps (1-3, 5 and 6 live in common.py and are shared with the Transformer):
  1. Load the chronological train / validation / test splits (same as TF-IDF).
  2. Tokenize each headline (utils.tokenize).
  3. Build a vocabulary from the training headlines only and encode every
     headline as a fixed-length list of word IDs.
  4. Model: trainable word embeddings -> bidirectional LSTM -> linear layer
     with one output per IIS score (-3..3).
  5. Train with class-weighted cross-entropy (about 61% of labels are 0) and
     keep the epoch with the best validation macro-F1.
  6. Evaluate on the full test set and on the LLM evaluation sample
     (datasets/llm_eval_sample.csv), and save the metrics to
     results/lstm_metrics.json.
"""

import sys

import numpy as np
import torch
from torch import nn

import common

# Model and training settings (report these).
EMB_DIM = 100     # embeddings are trained from scratch (no pretrained vectors)
HIDDEN = 128      # LSTM hidden size per direction
DROPOUT = 0.3
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3


class LSTMClassifier(nn.Module):
    """Embedding -> bidirectional LSTM -> dropout -> linear (7 IIS classes)."""

    def __init__(self, vocab_size: int, emb_dim: int = EMB_DIM, hidden: int = HIDDEN,
                 n_classes: int = common.N_CLASSES, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=common.PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)                         # (batch, len, emb_dim)
        # Pack so the LSTM stops at each headline's last real token instead of
        # reading the trailing padding (matters for the forward direction).
        lengths = (x != common.PAD).sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)                 # h_n: (2, batch, hidden)
        h = torch.cat([h_n[0], h_n[1]], dim=1)          # join both directions
        return self.fc(self.dropout(h))                 # (batch, 7)


def main() -> int:
    torch.manual_seed(common.SEED)
    np.random.seed(common.SEED)

    data = common.prepare_data()                                    # steps 1-3
    model = LSTMClassifier(len(data["vocab"]))                      # step 4
    best_epoch, best_val_f1 = common.train(                         # step 5
        model, data, epochs=EPOCHS, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    common.evaluate_and_save(model, data, "lstm", {                 # step 6
        "embedding": f"trained from scratch, dim {EMB_DIM}",
        "lstm": f"1 layer, bidirectional, hidden {HIDDEN} per direction",
        "classification": "final hidden states of both directions -> dropout -> linear",
        "dropout": DROPOUT, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE, "optimizer": "Adam",
        "loss": "cross-entropy with balanced class weights",
        "selected_epoch": best_epoch, "best_val_macro_f1": best_val_f1,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
