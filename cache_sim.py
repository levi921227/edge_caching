"""
cache_sim.py
────────────
Cache policy implementations and simulation engine.

Policies:
  LRUCache        – Least Recently Used (reactive)
  LFUCache        – Least Frequently Used (reactive)
  PopularityCache – Static top-N globally popular items (offline upper bound)
  DLCache         – Deep Learning proactive prefetch + reactive fallback

Simulation:
  simulate_caches          – single run, returns final hit rates
  simulate_caches_over_time – tracks hit rate trajectory for plotting
"""

from collections import OrderedDict, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Base
# ─────────────────────────────────────────────────────────────────────────────

class BaseCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.hits = 0
        self.misses = 0

    def access(self, item: int) -> bool:
        raise NotImplementedError

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def reset_stats(self):
        self.hits = self.misses = 0


# ─────────────────────────────────────────────────────────────────────────────
# LRU Cache
# ─────────────────────────────────────────────────────────────────────────────

class LRUCache(BaseCache):
    """
    Evicts the Least Recently Used item on miss.
    Implemented with OrderedDict for O(1) operations.
    """

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._cache: OrderedDict = OrderedDict()

    def access(self, item: int) -> bool:
        if item in self._cache:
            self._cache.move_to_end(item)
            self.hits += 1
            return True
        # Miss
        self.misses += 1
        if len(self._cache) >= self.capacity:
            self._cache.popitem(last=False)   # evict LRU (front)
        self._cache[item] = True
        return False


# ─────────────────────────────────────────────────────────────────────────────
# LFU Cache
# ─────────────────────────────────────────────────────────────────────────────

class LFUCache(BaseCache):
    """
    Evicts the Least Frequently Used item on miss.
    Ties are broken arbitrarily.
    """

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._freq: Dict[int, int] = {}

    def access(self, item: int) -> bool:
        if item in self._freq:
            self._freq[item] += 1
            self.hits += 1
            return True
        # Miss
        self.misses += 1
        if len(self._freq) >= self.capacity:
            lfu = min(self._freq, key=self._freq.__getitem__)
            del self._freq[lfu]
        self._freq[item] = 1
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Popularity Cache (offline upper-bound baseline)
# ─────────────────────────────────────────────────────────────────────────────

class PopularityCache(BaseCache):
    """
    Pre-loads the globally most popular items (computed from training data).
    Represents an offline oracle that knows the popularity distribution.
    This is a strong static baseline.
    """

    def __init__(self, capacity: int, popular_items):
        super().__init__(capacity)
        self._cache = set(list(popular_items)[:capacity])

    def access(self, item: int) -> bool:
        if item in self._cache:
            self.hits += 1
            return True
        self.misses += 1
        return False


# ─────────────────────────────────────────────────────────────────────────────
# DL-based Proactive Cache
# ─────────────────────────────────────────────────────────────────────────────

class DLCache(BaseCache):
    """
    Proactive edge cache driven by a trained DL model.

    Strategy:
      - Maintain a sliding window of recent requests as context.
      - Every `update_interval` requests, ask the model to predict the top-C
        most likely upcoming items and refresh the cache.
      - Each cached item carries a score (model probability).
      - On a reactive miss, evict the lowest-scored item so high-confidence
        model predictions are preserved.

    This simulates a smart base station that periodically runs inference
    on a lightweight edge AI accelerator.
    """

    def __init__(
        self,
        capacity: int,
        model,
        seq_len: int = 20,
        update_interval: int = 10,
        device: str = "cpu",
    ):
        super().__init__(capacity)
        self.model           = model
        self.seq_len         = seq_len
        self.update_interval = update_interval
        self.device          = device

        self._cache:   Dict[int, float] = {}   # item → model score
        self._history: List[int]        = []
        self._step:    int              = 0

    def _refresh_cache(self):
        if len(self._history) < self.seq_len:
            return
        ctx = self._history[-self.seq_len:]
        topk_items, topk_scores = self.model.predict_topk(
            ctx, k=self.capacity, device=self.device
        )
        # Replace cache with model's top-C predictions (scored)
        self._cache = {
            int(item): float(score)
            for item, score in zip(topk_items, topk_scores)
        }

    def access(self, item: int) -> bool:
        self._history.append(item)
        self._step += 1

        # Periodic proactive refresh
        if self._step % self.update_interval == 0:
            self._refresh_cache()

        if item in self._cache:
            self.hits += 1
            return True

        # Reactive insertion on miss — evict lowest-scored item
        self.misses += 1
        if len(self._cache) >= self.capacity:
            evict = min(self._cache, key=self._cache.__getitem__)
            del self._cache[evict]
        self._cache[item] = 0.0   # reactive items start with score 0
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Simulation Runners
# ─────────────────────────────────────────────────────────────────────────────

def _build_caches(capacity, model, seq_len, update_interval, device, popular_items):
    caches = {
        "LRU": LRUCache(capacity),
        "LFU": LFUCache(capacity),
    }
    if popular_items is not None:
        caches["Popularity"] = PopularityCache(capacity, popular_items)
    if model is not None:
        caches["DL-LSTM"] = DLCache(capacity, model, seq_len, update_interval, device)
    return caches


def simulate_caches(
    request_sequence: List[int],
    cache_capacity: int,
    model=None,
    seq_len: int = 20,
    update_interval: int = 10,
    device: str = "cpu",
    warmup_requests: int = 200,
    popular_items=None,
) -> Dict[str, float]:
    """
    Run all cache policies on the same request stream.

    Args:
        request_sequence : list of item indices (integer IDs)
        cache_capacity   : number of slots in the cache
        model            : trained DL model (None = skip DL policy)
        seq_len          : context window length for DL model
        update_interval  : steps between DL cache refreshes
        warmup_requests  : initial requests excluded from hit-rate stats
        popular_items    : pre-computed list of globally popular item IDs

    Returns:
        Dict mapping policy name → cache hit rate
    """
    caches = _build_caches(cache_capacity, model, seq_len, update_interval,
                           device, popular_items)

    # Warm-up (fills cache without counting stats)
    for item in request_sequence[:warmup_requests]:
        for c in caches.values():
            c.access(item)

    for c in caches.values():
        c.reset_stats()

    # Evaluation
    for item in request_sequence[warmup_requests:]:
        for c in caches.values():
            c.access(item)

    return {name: c.hit_rate for name, c in caches.items()}


def simulate_caches_over_time(
    request_sequence: List[int],
    cache_capacity: int,
    model=None,
    seq_len: int = 20,
    update_interval: int = 10,
    device: str = "cpu",
    window_size: int = 500,
    popular_items=None,
) -> Dict[str, List[float]]:
    """
    Track cumulative hit rate over time for plotting learning curves.
    Samples the hit rate every `window_size` requests.
    """
    caches = _build_caches(cache_capacity, model, seq_len, update_interval,
                           device, popular_items)
    results = {name: [] for name in caches}

    for i, item in enumerate(request_sequence):
        for name, c in caches.items():
            c.access(item)
        if (i + 1) % window_size == 0:
            for name, c in caches.items():
                results[name].append(c.hit_rate)

    return results
