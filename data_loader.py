"""
data_loader.py
──────────────
Load and preprocess request data for edge caching simulation.

Supports:
  - MovieLens 1M (auto-download)
  - Synthetic Zipf-distributed data (fallback / fast demo)
"""

import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


# ─────────────────────────────────────────────────────────────────────────────
# Download / Generate
# ─────────────────────────────────────────────────────────────────────────────

def download_movielens(data_dir: str = "./data") -> str:
    """Download and extract MovieLens 1M. Returns extracted directory path."""
    os.makedirs(data_dir, exist_ok=True)
    ml_dir = os.path.join(data_dir, "ml-1m")

    if os.path.exists(ml_dir):
        return ml_dir

    zip_path = os.path.join(data_dir, "ml-1m.zip")
    print("Downloading MovieLens 1M (~6 MB)...")
    urllib.request.urlretrieve(ML1M_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(data_dir)
    os.remove(zip_path)
    print("Download complete.")
    return ml_dir


def generate_synthetic_data(
    num_users: int = 500,
    num_items: int = 1000,
    num_requests: int = 60_000,
    zipf_alpha: float = 1.2,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Synthetic request stream with Zipf popularity distribution.
    Mimics real CDN / mobile data request patterns.
    """
    rng = np.random.default_rng(seed)

    # Item popularity: Zipf(alpha)
    ranks = np.arange(1, num_items + 1, dtype=float)
    probs = 1.0 / ranks ** zipf_alpha
    probs /= probs.sum()

    users = rng.integers(1, num_users + 1, size=num_requests)
    items = rng.choice(num_items, size=num_requests, p=probs) + 1  # 1-indexed
    timestamps = np.arange(num_requests)

    df = pd.DataFrame({"user_id": users, "item_id": items, "timestamp": timestamps})
    print(
        f"[Synthetic] {num_requests:,} requests | {num_items} items | "
        f"{num_users} users | Zipf α={zipf_alpha}"
    )
    return df


def load_movielens(data_dir: str = "./data"):
    """
    Load MovieLens 1M, falling back to synthetic data on failure.
    Returns (DataFrame[user_id, item_id, timestamp], is_real_dataset: bool)
    """
    try:
        ml_dir = download_movielens(data_dir)
        ratings = pd.read_csv(
            os.path.join(ml_dir, "ratings.dat"),
            sep="::",
            names=["user_id", "item_id", "rating", "timestamp"],
            engine="python",
            encoding="latin-1",
        )
        ratings = ratings.sort_values("timestamp").reset_index(drop=True)
        print(f"[MovieLens 1M] {len(ratings):,} ratings loaded.")
        return ratings[["user_id", "item_id", "timestamp"]], True
    except Exception as exc:
        print(f"Could not load MovieLens ({exc}). Using synthetic data.")
        return generate_synthetic_data(), False


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_data(
    df: pd.DataFrame,
    min_user_interactions: int = 20,
    test_ratio: float = 0.2,
):
    """
    1. Filter out low-activity users.
    2. Re-index items to 1..N (0 = padding).
    3. Chronological train/test split.

    Returns:
        train_df, test_df, num_items, item2idx, idx2item
    """
    counts = df["user_id"].value_counts()
    active = counts[counts >= min_user_interactions].index
    df = df[df["user_id"].isin(active)].copy()

    unique_items = sorted(df["item_id"].unique())
    item2idx = {it: i + 1 for i, it in enumerate(unique_items)}
    idx2item = {i: it for it, i in item2idx.items()}
    df["item_idx"] = df["item_id"].map(item2idx)

    num_items = len(unique_items)
    split = int(len(df) * (1 - test_ratio))
    train_df = df.iloc[:split].copy()
    test_df  = df.iloc[split:].copy()

    print(
        f"\nDataset stats:\n"
        f"  Total requests : {len(df):>8,}\n"
        f"  Unique items   : {num_items:>8,}\n"
        f"  Unique users   : {df['user_id'].nunique():>8,}\n"
        f"  Train requests : {len(train_df):>8,}\n"
        f"  Test  requests : {len(test_df):>8,}\n"
    )
    return train_df, test_df, num_items, item2idx, idx2item


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class RequestSequenceDataset(Dataset):
    """
    Sliding-window dataset for next-item prediction.

    Given a global request stream sorted by timestamp, creates
    (context_sequence, next_item) pairs with a sliding window.
    """

    def __init__(self, df: pd.DataFrame, seq_len: int = 20, stride: int = 1):
        super().__init__()
        self.seq_len = seq_len

        stream = df.sort_values("timestamp")["item_idx"].values

        seqs, targets = [], []
        for i in range(0, len(stream) - seq_len, stride):
            seqs.append(stream[i : i + seq_len])
            targets.append(stream[i + seq_len])

        self.sequences = np.array(seqs, dtype=np.int64)
        self.targets   = np.array(targets, dtype=np.int64)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.long),
            torch.tensor(self.targets[idx],   dtype=torch.long),
        )
