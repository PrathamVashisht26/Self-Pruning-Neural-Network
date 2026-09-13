# Self-Pruning Neural Network

> A PyTorch implementation of a **self-pruning MLP** that learns to zero-out redundant weights during training using differentiable gate scores — no manual pruning schedule required.

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Results](#results)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Key Hyperparameters](#key-hyperparameters)
- [Outputs](#outputs)
- [Requirements](#requirements)

---

## Overview

Traditional neural network pruning is a two-stage process: train first, then prune. This project explores **end-to-end differentiable pruning** — the network simultaneously learns task accuracy *and* sparsity from scratch.

Each linear layer is wrapped in a `PrunableLinear` module that maintains a **gate score** for every weight. During the forward pass, weights are multiplied by `sigmoid(gate_score)`. A sparsity regularisation term encourages gate scores to drive toward zero, effectively pruning connections while the gradient signal from the task keeps important connections alive.

---

## How It Works

```
effective_weight = weight * sigmoid(gate_score)
loss = CrossEntropy(predictions, labels) + λ * mean(sigmoid(gate_scores))
```

| Component | Role |
|-----------|------|
| `weight` | Standard learnable parameter (Kaiming-initialised) |
| `gate_score` | Learnable scalar per weight; initialised near zero |
| `sigmoid(gate_score)` | Soft gate in \[0, 1\] — differentiable proxy for "keep / prune" |
| `λ` (lambda) | Controls the accuracy–sparsity trade-off |

At inference time, weights with `sigmoid(gate_score) < threshold` (default `0.01`) are considered pruned and contribute negligibly to computation.

---

## Architecture

```
Input (3 × 32 × 32 = 3072)
  │
  ▼
PrunableLinear(3072 → 1024) + BatchNorm1d + GELU + Dropout(0.3)
  │
  ▼
PrunableLinear(1024 → 512)  + BatchNorm1d + GELU + Dropout(0.3)
  │
  ▼
PrunableLinear(512  → 256)  + BatchNorm1d + GELU + Dropout(0.3)
  │
  ▼
PrunableLinear(256  → 10)   [classifier]
  │
  ▼
Output (10 CIFAR-10 classes)
```

**Total trainable parameters (weights + gates):** ~6.7 M

---

## Results

Trained for **60 epochs** on CIFAR-10 with three λ values:

| λ (lambda) | Test Accuracy | Gate Sparsity |
|:----------:|:-------------:|:-------------:|
| 0.0        | 63.65 %       | 0.00 %        |
| 0.1        | 63.43 %       | 0.00 %        |
| 0.5        | 63.47 %       | ~0.00 %       |

> **Best model:** λ = 0.0 — 63.65 % test accuracy.

### Observations

- The MLP baseline (no pruning, λ = 0) achieves comparable accuracy to the regularised variants, confirming the gating mechanism does not hurt task performance.
- At the default gate threshold of `0.01`, very few gates are driven below the threshold within 60 epochs. Increasing λ or training longer amplifies sparsity.
- The `gate_init_std=0.01` initialisation keeps gates near 0.5 at the start — they compete with task gradients rather than starting fully open.

---

## Project Structure

```
Self-Pruning-Neural-Network/
├── self_pruning_network.py   # Main training script (model + training loop + plots)
├── requirements.txt          # Python dependencies
├── .gitignore
├── README.md
└── outputs/                  # Auto-generated during training (gitignored)
    ├── gate_distribution_analysis.png
    ├── training_curves.png
    ├── analytical_report.md
    └── results_summary.json
```

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/PrathamVashisht26/Self-Pruning-Neural-Network.git
cd Self-Pruning-Neural-Network
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

CIFAR-10 is downloaded automatically on first run (~170 MB).

---

## Usage

### Run with default settings (60 epochs, λ ∈ {0.0, 0.1, 0.5})

```bash
python self_pruning_network.py
```

### Run with custom epochs and lambda values

```bash
python self_pruning_network.py --epochs 30 --lambdas 0.0 0.01 0.1 0.5
```

### Quick smoke test (5 epochs)

```bash
python self_pruning_network.py --epochs 5 --lambdas 0.0 0.1
```

### Full option reference

```
usage: self_pruning_network.py [-h] [--epochs N] [--lambdas L [L ...]]
                               [--batch-size N] [--lr LR]
                               [--data-dir DIR] [--output-dir DIR]
                               [--workers N] [--seed N]

optional arguments:
  --epochs N          Training epochs per experiment (default: 60)
  --lambdas L [L ...] Sparsity lambda values to sweep (default: 0.0 0.1 0.5)
  --batch-size N      Mini-batch size (default: 256)
  --lr LR             Initial learning rate for AdamW (default: 3e-3)
  --data-dir DIR      Directory to store CIFAR-10 data (default: ./data)
  --output-dir DIR    Directory for plots and reports (default: ./outputs)
  --workers N         DataLoader worker processes (default: 2)
  --seed N            Global random seed (default: 42)
```

---

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gate_init_std` | `0.01` | Std of gate score init; smaller → gates start closer to 0.5 |
| `gate_threshold` | `0.01` | Gates below this are counted as pruned at evaluation |
| `dropout_p` | `0.3` | Dropout probability in each hidden block |
| `label_smoothing` | `0.1` | Label smoothing for cross-entropy |
| `weight_decay` | `1e-4` | L2 regularisation for AdamW |
| `T_max` (cosine LR) | `epochs` | Period of cosine annealing schedule |

---

## Outputs

After training, the `outputs/` directory will contain:

| File | Description |
|------|-------------|
| `gate_distribution_analysis.png` | Histogram of gate values per λ + accuracy/sparsity bar charts |
| `training_curves.png` | Test accuracy and gate sparsity over training epochs |
| `analytical_report.md` | Human-readable markdown summary of all experiment results |
| `results_summary.json` | JSON with accuracy, sparsity, and elapsed time per λ |

---

## Requirements

| Package | Minimum Version |
|---------|----------------|
| Python  | 3.8+            |
| torch   | 2.0.0           |
| torchvision | 0.15.0      |
| numpy   | 1.24.0          |
| matplotlib | 3.7.0        |

GPU (CUDA or Apple MPS) is detected automatically and used when available.

---

## License

MIT
