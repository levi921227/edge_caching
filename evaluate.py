"""
evaluate.py
───────────
Visualization and reporting utilities.

Functions:
  plot_training_curves    – loss vs. epoch
  plot_cache_comparison   – bar chart or line chart (vs capacity)
  plot_hit_rate_over_time – cumulative hit rate trajectory
  plot_topk_accuracy      – Acc@K curve
  print_summary_table     – formatted console table
"""

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


# Colour palette
_COLORS = {
    "LRU":        "#E74C3C",
    "LFU":        "#3498DB",
    "Popularity": "#2ECC71",
    "DL-LSTM":    "#9B59B6",
    "DL-Transformer": "#F39C12",
}
_MARKERS = {"LRU": "o", "LFU": "s", "Popularity": "D",
            "DL-LSTM": "^", "DL-Transformer": "v"}


# ─────────────────────────────────────────────────────────────────────────────
# Training curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    train_losses: List[float],
    val_losses:   Optional[List[float]] = None,
    save_path:    str = "results/training_curves.png",
):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label="Train Loss", color="#3498DB", linewidth=2)
    if val_losses:
        ax.plot(val_losses, label="Val Loss", color="#E74C3C",
                linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Cache hit-rate bar chart (single capacity)
# ─────────────────────────────────────────────────────────────────────────────

def plot_cache_comparison(
    results,
    cache_capacities=None,
    save_path: str = "results/cache_comparison.png",
):
    """
    If cache_capacities is None: bar chart for a single {policy: hit_rate} dict.
    If cache_capacities is provided: line chart for {capacity: {policy: hit_rate}}.
    """
    if cache_capacities is None:
        _bar_chart(results, save_path)
    else:
        _line_chart(results, cache_capacities, save_path)


def _bar_chart(results: Dict[str, float], save_path: str):
    policies   = list(results.keys())
    hit_rates  = [results[p] * 100 for p in policies]
    colors     = [_COLORS.get(p, "#888") for p in policies]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(policies, hit_rates, color=colors, edgecolor="black",
                  linewidth=0.8, width=0.5)

    for bar, rate in zip(bars, hit_rates):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.4,
                f"{rate:.1f}%", ha="center", va="bottom",
                fontsize=11, fontweight="bold")

    best_val = max(hit_rates)
    ax.set_ylim(0, best_val * 1.20)
    ax.set_ylabel("Cache Hit Rate (%)", fontsize=12)
    ax.set_title("Cache Policy Comparison", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def _line_chart(results, capacities, save_path: str):
    policies = list(next(iter(results.values())).keys())

    fig, ax = plt.subplots(figsize=(9, 5))
    for pol in policies:
        rates = [results[c][pol] * 100 for c in capacities]
        ax.plot(capacities, rates,
                label=pol,
                color=_COLORS.get(pol, "#888"),
                marker=_MARKERS.get(pol, "o"),
                linewidth=2, markersize=7)

    ax.set_xlabel("Cache Capacity (# items)", fontsize=12)
    ax.set_ylabel("Cache Hit Rate (%)", fontsize=12)
    ax.set_title("Hit Rate vs. Cache Capacity", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Hit rate over time
# ─────────────────────────────────────────────────────────────────────────────

def plot_hit_rate_over_time(
    time_results: Dict[str, List[float]],
    window_size:  int = 500,
    save_path:    str = "results/hit_rate_time.png",
):
    fig, ax = plt.subplots(figsize=(10, 5))

    for pol, rates in time_results.items():
        x = [(i + 1) * window_size for i in range(len(rates))]
        ax.plot(x, [r * 100 for r in rates],
                label=pol,
                color=_COLORS.get(pol, "#888"),
                linewidth=2)

    ax.set_xlabel("Request Count", fontsize=12)
    ax.set_ylabel("Cumulative Hit Rate (%)", fontsize=12)
    ax.set_title("Cache Hit Rate Over Time", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Top-K accuracy curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_topk_accuracy(
    topk_acc:  Dict[int, float],
    save_path: str = "results/topk_accuracy.png",
):
    ks  = sorted(topk_acc.keys())
    acc = [topk_acc[k] * 100 for k in ks]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, acc, "o-", color="#9B59B6", linewidth=2, markersize=8)
    for k, a in zip(ks, acc):
        ax.annotate(f"{a:.1f}%", (k, a), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)

    ax.set_xlabel("K  (Top-K predictions)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Top-K Next-Item Prediction Accuracy", fontsize=13, fontweight="bold")
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Console summary
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_table(
    cache_results: Dict[str, float],
    topk_acc:      Optional[Dict[int, float]] = None,
):
    best = max(cache_results.values())

    print("\n" + "=" * 52)
    print("  CACHE SIMULATION RESULTS")
    print("=" * 52)
    print(f"  {'Policy':<16} {'Hit Rate':>10}  {'':>6}")
    print("  " + "-" * 36)

    for pol, rate in cache_results.items():
        flag = "  ← Best" if rate == best else ""
        print(f"  {pol:<16} {rate*100:>9.2f}%{flag}")

    # Improvement over reactive baselines
    dl_key = next((k for k in cache_results if k.startswith("DL")), None)
    if dl_key:
        print()
        for base in ["LRU", "LFU"]:
            if base in cache_results:
                base_rate = cache_results[base]
                if base_rate > 0:
                    rel = (cache_results[dl_key] - base_rate) / base_rate * 100
                    print(f"  {dl_key} vs {base}: {rel:+.1f}% relative improvement")

    if topk_acc:
        print("\n" + "=" * 52)
        print("  TOP-K PREDICTION ACCURACY  (on test set)")
        print("=" * 52)
        print(f"  {'K':<8} {'Accuracy':>10}")
        print("  " + "-" * 22)
        for k, acc in sorted(topk_acc.items()):
            print(f"  Top-{k:<4} {acc*100:>9.2f}%")

    print("=" * 52)
