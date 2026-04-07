"""
train.py
────────
Training loop and evaluation utilities for the cache prediction model.

Includes:
  train_model          – full training with early stopping & LR scheduling
  evaluate_loss        – validation cross-entropy loss
  compute_topk_accuracy – top-K hit accuracy on a held-out dataset
"""

from typing import List, Optional, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Forward pass helper (works for both LSTM and Transformer)
# ─────────────────────────────────────────────────────────────────────────────

def _forward_last(model, sequences: torch.Tensor) -> torch.Tensor:
    """Return logits for the last position in the sequence."""
    if hasattr(model, "lstm"):            # LSTM returns (logits, hidden)
        logits, _ = model(sequences)
    else:                                 # Transformer returns logits directly
        logits = model(sequences)
    return logits[:, -1, :]               # (B, num_items+1)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    model: nn.Module,
    train_dataset: Dataset,
    val_dataset:   Optional[Dataset] = None,
    epochs:        int   = 15,
    batch_size:    int   = 256,
    lr:            float = 1e-3,
    device:        str   = "cpu",
    patience:      int   = 3,
) -> Tuple[nn.Module, List[float], List[float]]:
    """
    Train the cache prediction model with:
      - Adam optimizer + ReduceLROnPlateau scheduler
      - Gradient clipping (max_norm=1.0)
      - Early stopping on validation loss

    Returns:
        (best_model, train_losses, val_losses)
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 0 = padding

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0, pin_memory=False)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )

    train_losses: List[float] = []
    val_losses:   List[float] = []
    best_val_loss  = float("inf")
    patience_count = 0
    best_state     = None

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        batch_losses = []

        for seqs, targets in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs}",
                                  leave=False):
            seqs    = seqs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = _forward_last(model, seqs)        # (B, V)
            loss   = criterion(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        avg_train = float(np.mean(batch_losses))
        train_losses.append(avg_train)

        # ── Validate ───────────────────────────────────────────────────────
        if val_dataset is not None:
            avg_val = _eval_loss(model, val_dataset, batch_size, device, criterion)
            val_losses.append(avg_val)
            scheduler.step(avg_val)

            improved = avg_val < best_val_loss
            if improved:
                best_val_loss  = avg_val
                patience_count = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_count += 1

            lr_now = optimizer.param_groups[0]["lr"]
            mark   = " *" if improved else ""
            print(
                f"  Epoch {epoch:02d} | train={avg_train:.4f} | "
                f"val={avg_val:.4f} | lr={lr_now:.2e}{mark}"
            )

            if patience_count >= patience:
                print(f"  Early stopping triggered at epoch {epoch}.")
                break
        else:
            scheduler.step(avg_train)
            print(f"  Epoch {epoch:02d} | train={avg_train:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        print("  Best model weights restored.")

    return model, train_losses, val_losses


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _eval_loss(model, dataset, batch_size, device, criterion) -> float:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    losses = []
    with torch.no_grad():
        for seqs, targets in loader:
            seqs    = seqs.to(device)
            targets = targets.to(device)
            logits  = _forward_last(model, seqs)
            losses.append(criterion(logits, targets).item())
    return float(np.mean(losses))


def compute_topk_accuracy(
    model:      nn.Module,
    dataset:    Dataset,
    k_values:   List[int] = [1, 5, 10, 20, 50],
    batch_size: int = 256,
    device:     str = "cpu",
) -> Dict[int, float]:
    """
    Compute top-K prediction accuracy:
      Acc@K = fraction of test samples where the true next item
              appears in the model's top-K predicted items.
    """
    model.eval()
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    correct = {k: 0 for k in k_values}
    total   = 0

    with torch.no_grad():
        for seqs, targets in loader:
            seqs    = seqs.to(device)
            targets = targets.to(device)
            logits  = _forward_last(model, seqs)    # (B, V)
            logits[:, 0] = float("-inf")            # mask padding

            max_k   = max(k_values)
            _, topk = torch.topk(logits, max_k, dim=-1)  # (B, max_k)

            for k in k_values:
                preds_k = topk[:, :k]               # (B, k)
                hits = (preds_k == targets.unsqueeze(1)).any(dim=1)
                correct[k] += hits.sum().item()

            total += len(targets)

    return {k: correct[k] / total for k in k_values}
