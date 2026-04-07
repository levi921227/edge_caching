# Deep Learning-based Smart Edge Caching for Mobile Data Dissemination

A simulation framework comparing traditional cache replacement policies (LRU, LFU, Random) against deep learning-based predictive caching (LSTM / Transformer) on the MovieLens dataset or synthetic data.

## Project Structure

```
edge_caching/
├── main.py           # Entry point and argument parser
├── models.py         # LSTM and Transformer cache predictor models
├── train.py          # Training loop and top-k accuracy computation
├── cache_sim.py      # Cache simulator (LRU, LFU, Random, DL)
├── data_loader.py    # MovieLens loader, synthetic data generator, dataset class
├── evaluate.py       # Plotting and summary table utilities
├── make_slides.py    # Auto-generate PowerPoint slides from results
├── requirements.txt  # Python dependencies
├── data/             # Downloaded / generated datasets
└── results/          # Output plots, model checkpoints, slides
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Default: LSTM model on MovieLens-1M
python main.py

# Use Transformer model
python main.py --model transformer

# Skip download, use synthetic data
python main.py --use_synthetic

# Quick smoke test (5 epochs, fast mode)
python main.py --epochs 5 --fast
```

## Models

| Model | Description |
|-------|-------------|
| `lstm` | Embedding + stacked LSTM + FC head |
| `transformer` | Causal self-attention + FC head |

Both models output a probability distribution over all content items and expose a `predict_topk()` method used by the DL cache policy.

## Cache Policies Compared

- **LRU** — Least Recently Used
- **LFU** — Least Frequently Used
- **Random** — Random eviction
- **DL** — Deep learning-based predictive caching (LSTM or Transformer)

## Output

Results are saved to `results/`:
- `training_curves.png` — Training and validation loss curves
- `cache_comparison.png` — Hit rate comparison across policies
- `hit_rate_time.png` — Hit rate over time
- `topk_accuracy.png` — Top-k prediction accuracy
- `cache_vs_capacity.png` — Hit rate vs cache capacity
- `best_model.pt` — Best model checkpoint
- `edge_caching_slides.pptx` — Auto-generated presentation slides

## Requirements

- Python 3.8+
- PyTorch 2.0+
- numpy, pandas, matplotlib, tqdm
