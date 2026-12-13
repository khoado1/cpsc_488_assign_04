"""Part 1.2: classify financial news headlines by market impact (IIS) with a
Transformer encoder built from PyTorch components (no pretrained language model).

Steps (1-3, 5 and 6 live in common.py and are shared with the LSTM):
  1-3. Load the same splits, tokenize, build the training vocabulary, encode.
  4.   Model: trainable word embeddings + learned positional embeddings ->
       2 Transformer encoder layers (4 heads, feed-forward 256) with a padding
       mask -> mean pooling over the real tokens -> linear layer (7 IIS scores).
  5.   Train with class-weighted cross-entropy, Adam, learning rate 5e-4, and
       keep the epoch with the best validation macro-F1.
  6.   Evaluate on the full test set and the LLM evaluation sample, and save
       the metrics to results/transformer_metrics.json.
"""

import math
import sys

import numpy as np
import torch
import torch.nn as nn

import common

# Model and training settings (report these; section 1.2 asks for them).
D_MODEL = 128     # token embedding / model dimension (embeddings trained from scratch)
N_HEADS = 4       # attention heads
N_LAYERS = 2      # Transformer encoder layers
FF_DIM = 256      # feed-forward network dimension inside each layer
DROPOUT = 0.1
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 5e-4  # Transformers train less stably at 1e-3


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 ff_dim=FF_DIM, n_classes=common.N_CLASSES, max_len=common.MAX_LEN, dropout=DROPOUT):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=common.PAD)
        self.pos = nn.Embedding(max_len, d_model)        # learned positions
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim,
                                           dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x):
        pad_mask = x == common.PAD                                # True = ignore
        positions = torch.arange(x.size(1), device=x.device)
        h = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        h = h + self.pos(positions)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        # average the real tokens, skipping padding
        keep = (~pad_mask).unsqueeze(-1).float()
        h = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.fc(self.dropout(h))


def main() -> int:
    torch.manual_seed(common.SEED)
    np.random.seed(common.SEED)

    data = common.prepare_data()                                    # steps 1-3
    model = TransformerClassifier(len(data["vocab"]))               # step 4
    best_epoch, best_val_f1 = common.train(                         # step 5
        model, data, epochs=EPOCHS, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    common.evaluate_and_save(model, data, "transformer", {          # step 6
        "embedding": f"token embeddings trained from scratch, dim {D_MODEL}",
        "positional_embedding": f"learned (nn.Embedding({common.MAX_LEN}, {D_MODEL})), added to token embeddings",
        "encoder": f"{N_LAYERS} nn.TransformerEncoderLayer layers, {N_HEADS} heads, "
                   f"feed-forward dim {FF_DIM}, padding mask",
        "classification": "mean pooling over non-pad tokens -> dropout -> linear",
        "dropout": DROPOUT, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE, "optimizer": "Adam",
        "loss": "cross-entropy with balanced class weights",
        "selected_epoch": best_epoch, "best_val_macro_f1": best_val_f1,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
