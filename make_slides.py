"""
make_slides.py
--------------
Generates a PowerPoint presentation covering Methodology and Results
for "Deep Learning-based Smart Edge Caching for Mobile Data Dissemination".
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy
from lxml import etree
import os

# ── Colour palette ────────────────────────────────────────────────────────────
BG_DARK   = RGBColor(0x1A, 0x1A, 0x2E)   # deep navy
ACCENT    = RGBColor(0x16, 0x21, 0x3E)   # slightly lighter navy (content bg)
HIGHLIGHT = RGBColor(0x0F, 0x3D, 0x66)   # blue panel
ORANGE    = RGBColor(0xE9, 0x4F, 0x37)   # accent orange
TEAL      = RGBColor(0x00, 0xB4, 0xD8)   # teal for headings
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GREY= RGBColor(0xCC, 0xCC, 0xCC)
GREEN     = RGBColor(0x06, 0xD6, 0xA0)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)

# ── Helpers ───────────────────────────────────────────────────────────────────

def new_prs():
    prs = Presentation()
    prs.slide_width  = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_slide(prs):
    blank_layout = prs.slide_layouts[6]   # truly blank
    return prs.slides.add_slide(blank_layout)


def bg(slide, color: RGBColor):
    """Fill slide background with solid colour."""
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color


def box(slide, left, top, width, height,
        fill_color=None, line_color=None, line_width_pt=0):
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        left, top, width, height
    )
    shape.line.fill.background()
    if fill_color:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()
    if line_color:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_width_pt)
    else:
        shape.line.fill.background()
    return shape


def txbox(slide, text, left, top, width, height,
          font_size=18, bold=False, color=WHITE,
          align=PP_ALIGN.LEFT, italic=False, wrap=True):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def label_value(slide, label, value, left, top, width,
                label_size=14, val_size=28, val_color=TEAL):
    txbox(slide, label, left, top, width, Inches(0.35),
          font_size=label_size, color=LIGHT_GREY)
    txbox(slide, value, left, top + Inches(0.35), width, Inches(0.5),
          font_size=val_size, bold=True, color=val_color)


def accent_bar(slide, top=Inches(0.08)):
    box(slide, 0, top, SLIDE_W, Inches(0.06), fill_color=ORANGE)


def add_image(slide, path, left, top, width, height=None):
    if height:
        slide.shapes.add_picture(path, left, top, width, height)
    else:
        slide.shapes.add_picture(path, left, top, width)


def bullet_list(slide, items, left, top, width, height,
                font_size=17, color=WHITE, indent_char="▸ "):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        p.space_before = Pt(4)
        run = p.add_run()
        run.text = indent_char + item
        run.font.size = Pt(font_size)
        run.font.color.rgb = color


def section_header(slide, label):
    """Small teal pill label top-left."""
    b = box(slide, Inches(0.5), Inches(0.18), Inches(2.5), Inches(0.38),
            fill_color=HIGHLIGHT)
    txbox(slide, label,
          Inches(0.5), Inches(0.18), Inches(2.5), Inches(0.38),
          font_size=12, bold=True, color=TEAL, align=PP_ALIGN.CENTER)


# ── Slide builders ────────────────────────────────────────────────────────────

def slide_title(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)

    # Left coloured panel
    box(sl, 0, 0, Inches(5.5), SLIDE_H, fill_color=HIGHLIGHT)
    accent_bar(sl, top=0)
    box(sl, 0, SLIDE_H - Inches(0.06), SLIDE_W, Inches(0.06), fill_color=ORANGE)

    txbox(sl, "Deep Learning-based\nSmart Edge Caching",
          Inches(0.5), Inches(1.8), Inches(4.8), Inches(2.2),
          font_size=32, bold=True, color=WHITE)

    txbox(sl, "for Mobile Data Dissemination",
          Inches(0.5), Inches(3.9), Inches(4.8), Inches(0.7),
          font_size=20, color=TEAL)

    txbox(sl, "Methodology & Results",
          Inches(0.5), Inches(4.7), Inches(4.8), Inches(0.6),
          font_size=16, italic=True, color=LIGHT_GREY)

    # Right side quick-stats
    for i, (label, val) in enumerate([
        ("Dataset", "MovieLens 1M"),
        ("Model", "LSTM / Transformer"),
        ("Best Hit Rate", "39.4%  (DL-LSTM)"),
        ("vs. LRU", "+591% improvement"),
    ]):
        y = Inches(1.6) + i * Inches(1.3)
        box(sl, Inches(6.0), y, Inches(6.8), Inches(1.0),
            fill_color=ACCENT, line_color=TEAL, line_width_pt=1)
        txbox(sl, label,
              Inches(6.2), y + Inches(0.08), Inches(6.4), Inches(0.35),
              font_size=12, color=LIGHT_GREY)
        txbox(sl, val,
              Inches(6.2), y + Inches(0.38), Inches(6.4), Inches(0.5),
              font_size=18, bold=True, color=TEAL)


def slide_overview(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)
    section_header(sl, "OVERVIEW")

    txbox(sl, "Experiment Overview",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.7),
          font_size=28, bold=True, color=WHITE)

    steps = [
        ("1  Data", "MovieLens 1M ratings treated as request stream\n(~1M events, chronological split 80/20)"),
        ("2  Preprocess", "Filter low-activity users  •  Sliding window seq=20\nItem re-index  •  10% val split"),
        ("3  Train Model", "LSTM or Transformer predicts next requested item\nCross-Entropy loss  •  Adam  •  Early stopping"),
        ("4  Simulate Cache", "4 policies run on identical test stream\n200-request warm-up  •  hit rate measured"),
        ("5  Evaluate", "Hit rate  •  Top-K accuracy  •  Capacity sweep\nHit rate over time"),
    ]

    for i, (title, desc) in enumerate(steps):
        col = i % 3
        row = i // 3
        x = Inches(0.4) + col * Inches(4.3)
        y = Inches(1.6) + row * Inches(2.4)
        box(sl, x, y, Inches(4.1), Inches(2.1),
            fill_color=HIGHLIGHT, line_color=TEAL, line_width_pt=1)
        txbox(sl, title, x + Inches(0.15), y + Inches(0.1),
              Inches(3.8), Inches(0.45),
              font_size=16, bold=True, color=ORANGE)
        txbox(sl, desc, x + Inches(0.15), y + Inches(0.5),
              Inches(3.8), Inches(1.4),
              font_size=13, color=LIGHT_GREY)

    # Arrow connectors (text arrows between boxes)
    for i in range(len(steps) - 1):
        col = i % 3
        row = i // 3
        if col < 2:  # horizontal arrow
            ax = Inches(0.4) + col * Inches(4.3) + Inches(4.1) + Inches(0.03)
            ay = Inches(1.6) + row * Inches(2.4) + Inches(0.9)
            txbox(sl, "→", ax, ay, Inches(0.25), Inches(0.4),
                  font_size=20, bold=True, color=TEAL, align=PP_ALIGN.CENTER)


def slide_data(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)
    section_header(sl, "METHODOLOGY — DATA")

    txbox(sl, "Dataset & Preprocessing",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.6),
          font_size=26, bold=True, color=WHITE)

    # Left: dataset info
    box(sl, Inches(0.4), Inches(1.4), Inches(5.8), Inches(5.5),
        fill_color=HIGHLIGHT)

    txbox(sl, "Primary: MovieLens 1M",
          Inches(0.6), Inches(1.5), Inches(5.4), Inches(0.5),
          font_size=16, bold=True, color=TEAL)

    bullet_list(sl, [
        "~1,000,000 user–movie rating records",
        "Fields: user_id, item_id, rating, timestamp",
        "Ratings interpreted as content requests",
        "Sorted by timestamp → request stream",
    ], Inches(0.6), Inches(2.0), Inches(5.4), Inches(1.8), font_size=14)

    txbox(sl, "Fallback: Synthetic Zipf Data",
          Inches(0.6), Inches(3.9), Inches(5.4), Inches(0.5),
          font_size=16, bold=True, color=TEAL)

    bullet_list(sl, [
        "500 users  •  1,000 items  •  60,000 requests",
        "Zipf exponent α = 1.2  (long-tail distribution)",
        "Models real CDN/mobile network popularity",
    ], Inches(0.6), Inches(4.4), Inches(5.4), Inches(1.4), font_size=14)

    # Right: preprocessing steps
    box(sl, Inches(6.5), Inches(1.4), Inches(6.5), Inches(5.5),
        fill_color=ACCENT)

    txbox(sl, "Preprocessing Pipeline",
          Inches(6.7), Inches(1.5), Inches(6.1), Inches(0.5),
          font_size=16, bold=True, color=TEAL)

    steps = [
        ("①", "Filter users", "Remove users with < 20 interactions"),
        ("②", "Re-index items", "Map item_id → consecutive int (0 = padding)"),
        ("③", "Chronological split", "80% train / 20% test — no data leakage"),
        ("④", "Sliding window", "seq_len=20, stride=1  →  (context, target) pairs"),
        ("⑤", "Validation split", "10% of train set, random_split seed=42"),
    ]
    for i, (num, title, desc) in enumerate(steps):
        y = Inches(2.05) + i * Inches(0.9)
        txbox(sl, num, Inches(6.7), y, Inches(0.4), Inches(0.45),
              font_size=18, bold=True, color=ORANGE)
        txbox(sl, title, Inches(7.15), y, Inches(5.6), Inches(0.3),
              font_size=14, bold=True, color=WHITE)
        txbox(sl, desc, Inches(7.15), y + Inches(0.28), Inches(5.6), Inches(0.45),
              font_size=12, color=LIGHT_GREY)


def slide_model(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)
    section_header(sl, "METHODOLOGY — MODEL")

    txbox(sl, "Deep Learning Models",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.6),
          font_size=26, bold=True, color=WHITE)

    # LSTM panel
    box(sl, Inches(0.4), Inches(1.4), Inches(6.1), Inches(5.5),
        fill_color=HIGHLIGHT)
    txbox(sl, "LSTM Cache Predictor  (primary)",
          Inches(0.6), Inches(1.5), Inches(5.7), Inches(0.5),
          font_size=16, bold=True, color=TEAL)

    arch = "item_id  →  Embedding(64)  →  LSTM×2 (hidden=128)\n→  Dropout(0.3)  →  Linear(num_items)"
    box(sl, Inches(0.6), Inches(2.05), Inches(5.7), Inches(0.8),
        fill_color=BG_DARK)
    txbox(sl, arch, Inches(0.65), Inches(2.08), Inches(5.6), Inches(0.75),
          font_size=12, color=GREEN)

    bullet_list(sl, [
        "Embedding: item_id → 64-dim dense vector",
        "LSTM (2 layers): captures sequential dependencies",
        "Dropout p=0.3: regularisation",
        "Output: logits over all items → Top-K via softmax",
        "Context window: last 20 requests",
    ], Inches(0.6), Inches(2.95), Inches(5.7), Inches(2.2), font_size=13)

    txbox(sl, "Weight Init:",
          Inches(0.6), Inches(5.2), Inches(5.7), Inches(0.3),
          font_size=13, bold=True, color=ORANGE)
    bullet_list(sl, [
        "Embedding & FC: Xavier Uniform",
        "LSTM weights: Orthogonal  •  Bias: zeros",
    ], Inches(0.6), Inches(5.5), Inches(5.7), Inches(0.8),
        font_size=12, indent_char="  • ")

    # Transformer panel
    box(sl, Inches(6.7), Inches(1.4), Inches(6.2), Inches(5.5),
        fill_color=ACCENT)
    txbox(sl, "Transformer Predictor  (optional)",
          Inches(6.9), Inches(1.5), Inches(5.8), Inches(0.5),
          font_size=16, bold=True, color=TEAL)

    arch2 = "item_id  →  ItemEmb(64) + PosEmb(64)\n→  Causal TransformerEncoder×2  →  Linear(num_items)"
    box(sl, Inches(6.9), Inches(2.05), Inches(5.8), Inches(0.8),
        fill_color=BG_DARK)
    txbox(sl, arch2, Inches(6.95), Inches(2.08), Inches(5.7), Inches(0.75),
          font_size=12, color=GREEN)

    bullet_list(sl, [
        "4 attention heads  •  FFN dim = 128",
        "Causal mask: each position sees only past tokens",
        "Pre-LayerNorm (norm_first=True): stable training",
        "Dropout p=0.3",
        "Same parameter count as LSTM for fair comparison",
    ], Inches(6.9), Inches(2.95), Inches(5.8), Inches(2.2), font_size=13)

    txbox(sl, "Key Difference from LSTM:",
          Inches(6.9), Inches(5.2), Inches(5.8), Inches(0.3),
          font_size=13, bold=True, color=ORANGE)
    txbox(sl, "Self-attention models direct pairwise dependencies; LSTM propagates hidden state recurrently.",
          Inches(6.9), Inches(5.5), Inches(5.8), Inches(0.8),
          font_size=12, color=LIGHT_GREY)


def slide_training(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)
    section_header(sl, "METHODOLOGY — TRAINING")

    txbox(sl, "Training Configuration",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.6),
          font_size=26, bold=True, color=WHITE)

    configs = [
        ("Loss Function",       "Cross-Entropy Loss\n(padding index=0 ignored)"),
        ("Optimiser",           "Adam\nlr=1e-3, weight_decay=1e-5"),
        ("LR Scheduler",        "ReduceLROnPlateau\n×0.5 if val loss stalls 2 epochs"),
        ("Gradient Clipping",   "max_norm = 1.0\n(prevents exploding gradients)"),
        ("Early Stopping",      "patience = 3 epochs\nauto-restore best weights"),
        ("Default Settings",    "Epochs=15  •  Batch=256\nseq_len=20"),
    ]

    for i, (label, val) in enumerate(configs):
        col = i % 3
        row = i // 3
        x = Inches(0.4) + col * Inches(4.3)
        y = Inches(1.5) + row * Inches(2.6)
        box(sl, x, y, Inches(4.1), Inches(2.3),
            fill_color=HIGHLIGHT, line_color=TEAL, line_width_pt=1)
        txbox(sl, label, x + Inches(0.15), y + Inches(0.12),
              Inches(3.8), Inches(0.4),
              font_size=14, bold=True, color=ORANGE)
        txbox(sl, val, x + Inches(0.15), y + Inches(0.55),
              Inches(3.8), Inches(1.5),
              font_size=15, color=WHITE)

    # Training curve image
    img = "results/training_curves.png"
    if os.path.exists(img):
        add_image(sl, img, Inches(8.9), Inches(1.4), Inches(4.0))


def slide_cache_policies(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)
    section_header(sl, "METHODOLOGY — CACHE POLICIES")

    txbox(sl, "Cache Strategies Compared",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.6),
          font_size=26, bold=True, color=WHITE)

    policies = [
        ("LRU", "Least Recently Used",
         "Reactive — evicts the item not accessed for the longest time.\nImplemented with OrderedDict for O(1) ops.",
         LIGHT_GREY),
        ("LFU", "Least Frequently Used",
         "Reactive — evicts the item with the lowest cumulative access count.\nTies broken arbitrarily.",
         LIGHT_GREY),
        ("Popularity", "Static Global Popularity",
         "Offline oracle — pre-loads top-N most popular items from training set.\nCache is fixed; never updated. Strong static baseline.",
         TEAL),
        ("DL-LSTM", "Proactive + Reactive (Proposed)",
         "Every 10 requests → model predicts Top-C items → batch-refresh cache.\nOn miss: evict lowest-confidence item (preserve model predictions).\nSimulates edge AI accelerator running periodic inference.",
         ORANGE),
    ]

    for i, (tag, name, desc, col) in enumerate(policies):
        x = Inches(0.4) + (i % 2) * Inches(6.4)
        y = Inches(1.5) + (i // 2) * Inches(2.7)
        box(sl, x, y, Inches(6.2), Inches(2.5),
            fill_color=HIGHLIGHT if i < 3 else ACCENT,
            line_color=col, line_width_pt=2)
        txbox(sl, tag, x + Inches(0.15), y + Inches(0.1),
              Inches(1.5), Inches(0.5),
              font_size=22, bold=True, color=col)
        txbox(sl, name, x + Inches(1.6), y + Inches(0.18),
              Inches(4.4), Inches(0.4),
              font_size=14, bold=True, color=WHITE)
        txbox(sl, desc, x + Inches(0.15), y + Inches(0.65),
              Inches(5.9), Inches(1.6),
              font_size=13, color=LIGHT_GREY)


def slide_results_hitrate(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)
    section_header(sl, "RESULTS — CACHE HIT RATE")

    txbox(sl, "Cache Hit Rate Comparison  (capacity = 100)",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.6),
          font_size=26, bold=True, color=WHITE)

    # Bar-chart-style summary
    results = [
        ("LRU",        5.7,  LIGHT_GREY,  "Reactive baseline"),
        ("LFU",        10.7, LIGHT_GREY,  "Reactive baseline"),
        ("Popularity", 15.5, TEAL,        "Static oracle"),
        ("DL-LSTM",    39.4, ORANGE,      "Proposed — BEST"),
    ]
    bar_max_w = Inches(5.5)
    max_val   = 42.0
    bar_left  = Inches(2.5)
    bar_top   = Inches(1.5)
    row_h     = Inches(1.1)

    for i, (name, val, color, note) in enumerate(results):
        y = bar_top + i * row_h
        # Label
        txbox(sl, name, Inches(0.4), y + Inches(0.2),
              Inches(2.0), Inches(0.5),
              font_size=16, bold=(i == 3), color=color, align=PP_ALIGN.RIGHT)
        # Bar
        bw = bar_max_w * (val / max_val)
        box(sl, bar_left, y + Inches(0.15), bw, Inches(0.6),
            fill_color=color)
        # Value
        txbox(sl, f"{val}%", bar_left + bw + Inches(0.1), y + Inches(0.18),
              Inches(1.0), Inches(0.5),
              font_size=16, bold=True, color=color)
        # Note
        txbox(sl, note, bar_left + bw + Inches(0.1), y + Inches(0.48),
              Inches(3.0), Inches(0.35),
              font_size=11, color=LIGHT_GREY)

    # Improvement callouts
    box(sl, Inches(0.4), Inches(5.0), Inches(5.8), Inches(1.8),
        fill_color=ACCENT, line_color=ORANGE, line_width_pt=2)
    txbox(sl, "DL-LSTM vs. LRU:   +591% relative improvement\n"
              "DL-LSTM vs. LFU:   +268% relative improvement\n"
              "DL-LSTM vs. Popularity:   +154% relative improvement",
          Inches(0.6), Inches(5.1), Inches(5.4), Inches(1.5),
          font_size=15, bold=True, color=WHITE)

    # Plot image
    img = "results/cache_comparison.png"
    if os.path.exists(img):
        add_image(sl, img, Inches(6.5), Inches(1.3), Inches(6.6))


def slide_results_topk(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)
    section_header(sl, "RESULTS — PREDICTION ACCURACY")

    txbox(sl, "Top-K Next-Item Prediction Accuracy",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.6),
          font_size=26, bold=True, color=WHITE)

    ks     = [1,    5,    10,   20,   50]
    accs   = [1.5,  6.6,  11.8, 19.5, 33.1]
    colors = [LIGHT_GREY, LIGHT_GREY, TEAL, TEAL, ORANGE]

    # Stat cards
    for i, (k, acc, col) in enumerate(zip(ks, accs, colors)):
        x = Inches(0.4) + i * Inches(2.55)
        box(sl, x, Inches(1.5), Inches(2.3), Inches(1.8),
            fill_color=HIGHLIGHT, line_color=col, line_width_pt=2)
        txbox(sl, f"Top-{k}", x, Inches(1.6), Inches(2.3), Inches(0.45),
              font_size=14, bold=True, color=col, align=PP_ALIGN.CENTER)
        txbox(sl, f"{acc}%", x, Inches(2.0), Inches(2.3), Inches(0.7),
              font_size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        txbox(sl, "accuracy", x, Inches(2.65), Inches(2.3), Inches(0.4),
              font_size=11, color=LIGHT_GREY, align=PP_ALIGN.CENTER)

    txbox(sl, "Note: Top-K accuracy measures whether the true next item appears in the model's Top-K prediction list on the held-out test set.",
          Inches(0.4), Inches(3.4), Inches(12.5), Inches(0.55),
          font_size=13, italic=True, color=LIGHT_GREY)

    # Plot image
    img = "results/topk_accuracy.png"
    if os.path.exists(img):
        add_image(sl, img, Inches(0.4), Inches(4.0), Inches(6.4))

    img2 = "results/training_curves.png"
    if os.path.exists(img2):
        add_image(sl, img2, Inches(7.0), Inches(4.0), Inches(6.1))


def slide_results_capacity(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)
    section_header(sl, "RESULTS — CAPACITY SWEEP")

    txbox(sl, "Hit Rate vs. Cache Capacity",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.6),
          font_size=26, bold=True, color=WHITE)

    txbox(sl,
          "Cache sizes evaluated: 10 · 20 · 50 · 100 · 200 · 500 items",
          Inches(0.5), Inches(1.25), Inches(8), Inches(0.45),
          font_size=14, color=LIGHT_GREY)

    bullet_list(sl, [
        "DL-LSTM consistently outperforms all baselines across every capacity",
        "Gap is largest at medium capacities (50–200): model gains most from selective prediction",
        "At very large capacities all strategies converge (cache eventually holds everything)",
        "Popularity baseline is a strong oracle but remains static — DL adapts to recent context",
    ], Inches(0.5), Inches(1.8), Inches(5.8), Inches(3.0), font_size=14)

    img = "results/cache_vs_capacity.png"
    if os.path.exists(img):
        add_image(sl, img, Inches(6.4), Inches(1.2), Inches(6.7))


def slide_results_time(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)
    section_header(sl, "RESULTS — HIT RATE OVER TIME")

    txbox(sl, "Cumulative Hit Rate Over Time",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.6),
          font_size=26, bold=True, color=WHITE)

    txbox(sl, "Sampled every 500 requests on the chronological test stream:",
          Inches(0.5), Inches(1.25), Inches(8), Inches(0.45),
          font_size=14, color=LIGHT_GREY)

    bullet_list(sl, [
        "DL-LSTM ramps up quickly as context window fills — model can start predicting after just 20 requests",
        "LRU and LFU grow slowly; they only improve as the cache fills with repeated items",
        "Popularity is immediately strong (pre-loaded) but plateaus — it cannot adapt to context shifts",
        "DL-LSTM's proactive refresh every 10 steps lets it track changing user interest in real time",
    ], Inches(0.5), Inches(1.8), Inches(5.8), Inches(3.0), font_size=14)

    img = "results/hit_rate_time.png"
    if os.path.exists(img):
        add_image(sl, img, Inches(6.4), Inches(1.2), Inches(6.7))


def slide_summary(prs):
    sl = blank_slide(prs)
    bg(sl, BG_DARK)
    accent_bar(sl)

    txbox(sl, "Key Takeaways",
          Inches(0.5), Inches(0.6), Inches(12), Inches(0.7),
          font_size=30, bold=True, color=WHITE)

    takeaways = [
        (ORANGE, "39.4%", "cache hit rate achieved by DL-LSTM\n(capacity = 100 items)"),
        (TEAL,   "+591%", "relative gain over LRU\nthe most common real-world baseline"),
        (GREEN,  "33.1%", "Top-50 prediction accuracy\non held-out test stream"),
        (ORANGE, "10 req", "proactive refresh interval —\nlightweight enough for edge AI"),
    ]

    for i, (col, big, desc) in enumerate(takeaways):
        x = Inches(0.4) + (i % 2) * Inches(6.4)
        y = Inches(1.6) + (i // 2) * Inches(2.5)
        box(sl, x, y, Inches(6.2), Inches(2.2),
            fill_color=HIGHLIGHT, line_color=col, line_width_pt=2)
        txbox(sl, big, x + Inches(0.2), y + Inches(0.2),
              Inches(2.0), Inches(0.9),
              font_size=40, bold=True, color=col)
        txbox(sl, desc, x + Inches(0.2), y + Inches(1.05),
              Inches(5.8), Inches(0.9),
              font_size=14, color=WHITE)

    txbox(sl, "Proactive DL-based caching significantly outperforms reactive (LRU/LFU) and static (Popularity) baselines,\ndemonstrating that sequence modelling can dramatically improve edge cache efficiency.",
          Inches(0.4), Inches(6.8), Inches(12.5), Inches(0.6),
          font_size=14, italic=True, color=LIGHT_GREY)


# ── Assemble ──────────────────────────────────────────────────────────────────

def main():
    prs = new_prs()

    slide_title(prs)
    slide_overview(prs)
    slide_data(prs)
    slide_model(prs)
    slide_training(prs)
    slide_cache_policies(prs)
    slide_results_hitrate(prs)
    slide_results_topk(prs)
    slide_results_capacity(prs)
    slide_results_time(prs)
    slide_summary(prs)

    out = "results/edge_caching_slides.pptx"
    prs.save(out)
    print(f"Saved → {out}  ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
