"""
main.py
───────
Entry point for "Deep Learning-based Smart Edge Caching
for Mobile Data Dissemination".

Usage examples:
  python main.py                         # defaults (LSTM, MovieLens)
  python main.py --model transformer     # use Transformer
  python main.py --use_synthetic         # skip download, use synthetic data
  python main.py --epochs 5 --fast       # quick smoke test
"""

import argparse
import os

import numpy as np
import torch

from data_loader import (
    RequestSequenceDataset,
    generate_synthetic_data,
    load_movielens,
    preprocess_data,
)
from models import LSTMCachePredictor, TransformerCachePredictor
from cache_sim import simulate_caches, simulate_caches_over_time
from train import train_model, compute_topk_accuracy
from evaluate import (
    plot_cache_comparison,
    plot_hit_rate_over_time,
    plot_topk_accuracy,
    plot_training_curves,
    print_summary_table,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Device: CUDA ({torch.cuda.get_device_name(0)})")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        print("Device: Apple MPS")
    else:
        dev = torch.device("cpu")
        print("Device: CPU")
    return dev


def compute_popular_items(train_df, top_n: int = 1000):
    """Return item indices sorted by training-set frequency (most popular first)."""
    return (
        train_df["item_idx"]
        .value_counts()
        .index
        .tolist()
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    os.makedirs("results", exist_ok=True)
    device = get_device()

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print("\n" + "─" * 55)
    print("[Step 1/4]  Loading data")
    print("─" * 55)

    if args.use_synthetic:
        df, _ = generate_synthetic_data(
            num_users=500, num_items=1000, num_requests=60_000
        ), True
        df = df  # already a DataFrame
    else:
        df, _ = load_movielens(data_dir="./data")

    train_df, test_df, num_items, item2idx, idx2item = preprocess_data(
        df,
        min_user_interactions=args.min_interactions,
        test_ratio=0.2,
    )

    popular_items = compute_popular_items(train_df)

    # ── 2. Datasets ───────────────────────────────────────────────────────────
    print("\n" + "─" * 55)
    print("[Step 2/4]  Building sequence datasets")
    print("─" * 55)

    train_dataset = RequestSequenceDataset(train_df, seq_len=args.seq_len, stride=1)
    test_dataset  = RequestSequenceDataset(test_df,  seq_len=args.seq_len, stride=1)

    val_n   = max(1, int(len(train_dataset) * 0.1))
    train_n = len(train_dataset) - val_n
    train_sub, val_sub = torch.utils.data.random_split(
        train_dataset, [train_n, val_n],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"  Train={train_n:,}  Val={val_n:,}  Test={len(test_dataset):,}")

    # ── 3. Model ──────────────────────────────────────────────────────────────
    print("\n" + "─" * 55)
    print(f"[Step 3/4]  Training {args.model.upper()} model")
    print("─" * 55)

    if args.model == "lstm":
        model = LSTMCachePredictor(
            num_items    = num_items,
            embedding_dim= args.embed_dim,
            hidden_dim   = args.hidden_dim,
            num_layers   = args.num_layers,
            dropout      = 0.3,
        )
    else:
        model = TransformerCachePredictor(
            num_items    = num_items,
            embedding_dim= args.embed_dim,
            num_heads    = 4,
            num_layers   = args.num_layers,
            dropout      = 0.3,
            max_seq_len  = args.seq_len,
        )

    print(f"  Parameters: {model.param_count():,}")

    model, train_losses, val_losses = train_model(
        model        = model,
        train_dataset= train_sub,
        val_dataset  = val_sub,
        epochs       = args.epochs,
        batch_size   = args.batch_size,
        lr           = args.lr,
        device       = device,
        patience     = args.patience,
    )

    torch.save(model.state_dict(), "results/best_model.pt")
    print("  Model saved → results/best_model.pt")
    plot_training_curves(train_losses, val_losses)

    # ── 4. Evaluate ───────────────────────────────────────────────────────────
    print("\n" + "─" * 55)
    print("[Step 4/4]  Cache simulation & evaluation")
    print("─" * 55)

    # 4a. Top-K prediction accuracy
    print("\n  [4a] Top-K next-item accuracy ...")
    topk_acc = compute_topk_accuracy(
        model, test_dataset,
        k_values=[1, 5, 10, 20, 50],
        device=device,
    )
    plot_topk_accuracy(topk_acc)

    # Test request stream (chronological)
    test_stream = test_df.sort_values("timestamp")["item_idx"].values.tolist()

    # 4b. Single cache capacity comparison
    print(f"\n  [4b] Cache hit rate (capacity={args.cache_size}) ...")
    cache_results = simulate_caches(
        request_sequence = test_stream,
        cache_capacity   = args.cache_size,
        model            = model,
        seq_len          = args.seq_len,
        update_interval  = args.update_interval,
        device           = device,
        warmup_requests  = 200,
        popular_items    = popular_items,
    )
    print_summary_table(cache_results, topk_acc)
    plot_cache_comparison(cache_results)

    # 4c. Vary cache capacity
    print("\n  [4c] Sweep cache capacity ...")
    capacities = [10, 20, 50, 100, 200, 500]
    cap_results = {}
    for cap in capacities:
        cap_results[cap] = simulate_caches(
            request_sequence = test_stream,
            cache_capacity   = cap,
            model            = model,
            seq_len          = args.seq_len,
            update_interval  = args.update_interval,
            device           = device,
            warmup_requests  = 200,
            popular_items    = popular_items,
        )
        row = " | ".join(f"{k}: {v*100:.1f}%" for k, v in cap_results[cap].items())
        print(f"    Cap={cap:4d}: {row}")

    plot_cache_comparison(cap_results, cache_capacities=capacities,
                          save_path="results/cache_vs_capacity.png")

    # 4d. Hit rate over time
    print("\n  [4d] Hit rate over time ...")
    time_results = simulate_caches_over_time(
        request_sequence = test_stream,
        cache_capacity   = args.cache_size,
        model            = model,
        seq_len          = args.seq_len,
        update_interval  = args.update_interval,
        device           = device,
        window_size      = 500,
        popular_items    = popular_items,
    )
    plot_hit_rate_over_time(time_results)

    print("\n  All plots saved to ./results/")
    print("=" * 55)
    print("  DONE")
    print("=" * 55)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="DL-based Smart Edge Caching",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    p.add_argument("--use_synthetic",    action="store_true",
                   help="Skip MovieLens download; use synthetic Zipf data")
    p.add_argument("--min_interactions", type=int, default=20,
                   help="Min per-user interactions to keep")

    # Model
    p.add_argument("--model",      type=str, default="lstm",
                   choices=["lstm", "transformer"])
    p.add_argument("--embed_dim",  type=int, default=64,
                   help="Item embedding dimension")
    p.add_argument("--hidden_dim", type=int, default=128,
                   help="LSTM hidden size (ignored for Transformer)")
    p.add_argument("--num_layers", type=int, default=2,
                   help="Number of LSTM / Transformer layers")
    p.add_argument("--seq_len",    type=int, default=20,
                   help="Context window length")

    # Training
    p.add_argument("--epochs",     type=int,   default=15)
    p.add_argument("--batch_size", type=int,   default=256)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--patience",   type=int,   default=3,
                   help="Early stopping patience (epochs)")

    # Cache simulation
    p.add_argument("--cache_size",       type=int, default=100,
                   help="Default cache capacity for single-run experiments")
    p.add_argument("--update_interval",  type=int, default=10,
                   help="Requests between DL cache refreshes")

    # Convenience
    p.add_argument("--fast", action="store_true",
                   help="Quick run: 3 epochs, synthetic data, smaller model")

    args = p.parse_args()

    if args.fast:
        args.use_synthetic = True
        args.epochs        = 3
        args.embed_dim     = 32
        args.hidden_dim    = 64
        args.num_layers    = 1
        args.batch_size    = 512
        args.patience      = 1
        print("[--fast mode] Using synthetic data, 3 epochs, small model.")

    main(args)
