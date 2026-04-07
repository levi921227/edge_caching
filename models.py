"""
models.py
─────────
Lightweight Deep Learning models for edge cache content prediction.

Models:
  LSTMCachePredictor        – embedding + stacked LSTM + FC head
  TransformerCachePredictor – causal self-attention + FC head

Both output a probability distribution over all content items and
expose a predict_topk() helper used by the DL cache policy.
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# LSTM Model
# ─────────────────────────────────────────────────────────────────────────────

class LSTMCachePredictor(nn.Module):
    """
    Architecture:
        item_id ──→ Embedding(D) ──→ LSTM x L ──→ Dropout ──→ Linear(V)

    Input  : (batch, seq_len)  — item index sequence
    Output : (batch, seq_len, num_items+1)  — per-step logits
    """

    def __init__(
        self,
        num_items: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_items  = num_items
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_items + 1)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x, hidden=None):
        emb = self.dropout(self.embedding(x))   # (B, L, D)
        out, hidden = self.lstm(emb, hidden)     # (B, L, H)
        out = self.dropout(out)
        logits = self.fc(out)                    # (B, L, V)
        return logits, hidden

    @torch.no_grad()
    def predict_topk(self, sequence, k: int = 50, device="cpu"):
        """
        Given a list of item indices (context window), return top-K
        predicted next items and their probabilities.
        """
        self.eval()
        x = torch.tensor(sequence, dtype=torch.long).unsqueeze(0).to(device)
        logits, _ = self.forward(x)
        last = logits[0, -1, :].clone()
        last[0] = float("-inf")   # mask padding index
        probs = torch.softmax(last, dim=-1)
        topk_vals, topk_idxs = torch.topk(probs, k)
        return topk_idxs.cpu().numpy(), topk_vals.cpu().numpy()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Transformer Model
# ─────────────────────────────────────────────────────────────────────────────

class TransformerCachePredictor(nn.Module):
    """
    Causal Transformer for next-item prediction.

    Architecture:
        item_id ──→ ItemEmb + PosEmb ──→ TransformerEncoder (causal) ──→ Linear(V)

    Lightweight: dim=64, 4 heads, 2 layers, FFN=128  ≈ same param budget as LSTM.
    """

    def __init__(
        self,
        num_items: int,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
        max_seq_len: int = 100,
    ):
        super().__init__()
        self.num_items     = num_items
        self.embedding_dim = embedding_dim

        self.item_emb = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.pos_emb  = nn.Embedding(max_seq_len, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN: more stable training
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embedding_dim, num_items + 1)

        self._init_weights()

    def _init_weights(self):
        for emb in [self.item_emb, self.pos_emb]:
            nn.init.xavier_uniform_(emb.weight)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def _causal_mask(self, seq_len: int, device):
        """Upper-triangular boolean mask (True = ignore)."""
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(self, x):
        B, L = x.shape
        positions = torch.arange(L, device=x.device).unsqueeze(0)  # (1, L)
        emb = self.dropout(self.item_emb(x) + self.pos_emb(positions))
        mask = self._causal_mask(L, x.device)
        out  = self.transformer(emb, mask=mask, is_causal=True)
        return self.fc(out)   # (B, L, V)

    @torch.no_grad()
    def predict_topk(self, sequence, k: int = 50, device="cpu"):
        self.eval()
        x = torch.tensor(sequence, dtype=torch.long).unsqueeze(0).to(device)
        logits = self.forward(x)
        last = logits[0, -1, :].clone()
        last[0] = float("-inf")
        probs = torch.softmax(last, dim=-1)
        topk_vals, topk_idxs = torch.topk(probs, k)
        return topk_idxs.cpu().numpy(), topk_vals.cpu().numpy()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
