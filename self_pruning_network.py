# -*- coding: utf-8 -*-
import os
import io
import sys
import time
import json
import pathlib
import warnings
import argparse

if sys.stdout and hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[Device] Using: {device}")
    return device


class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, gate_init_std=0.01):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / np.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

        self.gate_scores = nn.Parameter(
            torch.randn(out_features, in_features) * gate_init_std
        )

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weight = self.weight * gates
        return F.linear(x, pruned_weight, self.bias)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


class SelfPruningNet(nn.Module):
    INPUT_DIM = 3 * 32 * 32
    NUM_CLASSES = 10

    def __init__(self, dropout_p=0.3):
        super().__init__()

        def block(in_f, out_f):
            return nn.Sequential(
                PrunableLinear(in_f, out_f),
                nn.BatchNorm1d(out_f),
                nn.GELU(),
                nn.Dropout(p=dropout_p),
            )

        self.feature_extractor = nn.Sequential(
            block(self.INPUT_DIM, 1024),
            block(1024, 512),
            block(512, 256),
        )
        self.classifier = PrunableLinear(256, self.NUM_CLASSES)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.feature_extractor(x)
        return self.classifier(x)


def compute_sparsity_loss(model):
    total_loss = torch.tensor(0.0, device=next(model.parameters()).device)
    n_layers = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            total_loss = total_loss + gates.mean()
            n_layers += 1
    return total_loss / max(n_layers, 1)


def get_cifar10_loaders(data_dir="./data", batch_size=256, num_workers=2):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, lambda_sparse, device, scaler=None):
    model.train()
    total_ce = 0.0
    total_sparse = 0.0
    total_loss = 0.0
    correct = 0
    n_samples = 0
    use_amp = scaler is not None

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(images)
                ce_loss = criterion(logits, labels)
                sparse_loss = compute_sparsity_loss(model)
                loss = ce_loss + lambda_sparse * sparse_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            ce_loss = criterion(logits, labels)
            sparse_loss = compute_sparsity_loss(model)
            loss = ce_loss + lambda_sparse * sparse_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        bs = labels.size(0)
        total_ce += ce_loss.item() * bs
        total_sparse += sparse_loss.item() * bs
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == labels).sum().item()
        n_samples += bs

    return {
        "ce_loss": total_ce / n_samples,
        "sparse_loss": total_sparse / n_samples,
        "total_loss": total_loss / n_samples,
        "accuracy": correct / n_samples * 100.0,
    }


@torch.no_grad()
def evaluate(model, loader, device, gate_threshold=1e-2):
    model.eval()
    correct = 0
    n_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        correct += (logits.argmax(1) == labels).sum().item()
        n_samples += labels.size(0)

    all_gates = []
    total_gates = 0
    pruned_gates = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores).cpu().numpy().ravel()
            all_gates.append(gates)
            total_gates += gates.size
            pruned_gates += (gates < gate_threshold).sum()

    sparsity = (pruned_gates / total_gates * 100.0) if total_gates > 0 else 0.0

    return {
        "accuracy": correct / n_samples * 100.0,
        "sparsity_level": sparsity,
        "gate_values": np.concatenate(all_gates) if all_gates else np.array([]),
    }


def run_experiment(lambda_sparse, train_loader, test_loader, device,
                   epochs=60, lr=3e-3, weight_decay=1e-4):
    print(f"\n{'='*60}")
    print(f"  Experiment  lambda = {lambda_sparse}")
    print(f"{'='*60}")

    model = SelfPruningNet(dropout_p=0.3).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    history = []
    best_acc = 0.0
    best_state = None
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        train_stats = train_one_epoch(
            model, train_loader, optimizer, criterion,
            lambda_sparse, device, scaler
        )
        scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            eval_stats = evaluate(model, test_loader, device)
            train_stats.update({
                "epoch": epoch,
                "test_acc": eval_stats["accuracy"],
                "sparsity": eval_stats["sparsity_level"],
            })
            history.append(train_stats)

            if eval_stats["accuracy"] > best_acc:
                best_acc = eval_stats["accuracy"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            print(
                f"  [Epoch {epoch:>3d}/{epochs}]  "
                f"Loss: {train_stats['total_loss']:.4f}  "
                f"CE: {train_stats['ce_loss']:.4f}  "
                f"Sparse: {train_stats['sparse_loss']:.4f}  "
                f"TrainAcc: {train_stats['accuracy']:.2f}%  "
                f"TestAcc: {eval_stats['accuracy']:.2f}%  "
                f"Sparsity: {eval_stats['sparsity_level']:.2f}%"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    final = evaluate(model, test_loader, device)
    elapsed = time.time() - t_start

    print(f"\n  [OK] Final Test Accuracy : {final['accuracy']:.2f}%")
    print(f"  [OK] Sparsity Level      : {final['sparsity_level']:.2f}%")
    print(f"  [OK] Training time       : {elapsed:.0f}s")

    return {
        "lambda": lambda_sparse,
        "accuracy": final["accuracy"],
        "sparsity_level": final["sparsity_level"],
        "gate_values": final["gate_values"],
        "history": history,
        "model": model,
        "elapsed_s": elapsed,
    }


def plot_gate_distributions(results, best_idx, output_dir):
    n = len(results)
    lambdas = [r["lambda"] for r in results]
    accs = [r["accuracy"] for r in results]
    sparse = [r["sparsity_level"] for r in results]
    palette = ["#4FC3F7", "#81C784", "#FFB74D", "#F06292"]

    fig = plt.figure(figsize=(6 * n, 10), facecolor="#0F172A")
    gs = GridSpec(2, n, figure=fig, hspace=0.45, wspace=0.35)

    for i, r in enumerate(results):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor("#1E293B")
        gates = r["gate_values"]
        color = palette[i % len(palette)]
        border_color = "#FFD700" if i == best_idx else color

        ax.hist(gates, bins=80, color=color, alpha=0.85, edgecolor="none", density=True)
        ax.axvline(x=0.01, color="#FF6B6B", linestyle="--",
                   linewidth=1.5, label="Prune threshold (0.01)")
        ax.axvline(x=gates.mean(), color="#FFFFFF", linestyle=":",
                   linewidth=1.5, label=f"Mean = {gates.mean():.3f}")

        title_suffix = " [BEST]" if i == best_idx else ""
        ax.set_title(
            f"lambda = {r['lambda']}{title_suffix}\n"
            f"Acc={r['accuracy']:.1f}%  |  Sparsity={r['sparsity_level']:.1f}%",
            color="#E2E8F0", fontsize=12, fontweight="bold", pad=10,
        )
        ax.set_xlabel("Gate Value  sigmoid(gate_score)", color="#94A3B8", fontsize=10)
        ax.set_ylabel("Density", color="#94A3B8", fontsize=10)
        ax.tick_params(colors="#94A3B8")
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.5 if i == best_idx else 1.0)
        ax.legend(fontsize=8, framealpha=0.3, labelcolor="#E2E8F0", facecolor="#0F172A")

    lambda_labels = [str(l) for l in lambdas]
    x_pos = np.arange(n)
    bar_kw = dict(width=0.55, zorder=3)

    ax_acc = fig.add_subplot(gs[1, :n // 2 if n > 2 else 0:n // 2 + 1 if n > 2 else None])
    ax_acc.set_facecolor("#1E293B")
    bars = ax_acc.bar(x_pos, accs, color=palette[:n], **bar_kw)
    bars[best_idx].set_edgecolor("#FFD700")
    bars[best_idx].set_linewidth(2.5)
    ax_acc.set_xticks(x_pos)
    ax_acc.set_xticklabels(lambda_labels, color="#94A3B8")
    ax_acc.set_ylim(max(0, min(accs) - 3), min(100, max(accs) + 3))
    ax_acc.set_ylabel("Test Accuracy (%)", color="#94A3B8")
    ax_acc.set_xlabel("Lambda", color="#94A3B8")
    ax_acc.set_title("Test Accuracy vs Lambda", color="#E2E8F0", fontweight="bold")
    ax_acc.tick_params(colors="#94A3B8")
    ax_acc.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax_acc.grid(axis="y", alpha=0.2, color="#475569")
    for spine in ax_acc.spines.values():
        spine.set_edgecolor("#334155")
    for bar, acc in zip(bars, accs):
        ax_acc.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{acc:.2f}%", ha="center", va="bottom",
            color="#E2E8F0", fontsize=9, fontweight="bold",
        )

    ax_sp = fig.add_subplot(gs[1, n // 2 + (1 if n > 2 else 0):])
    ax_sp.set_facecolor("#1E293B")
    bars2 = ax_sp.bar(x_pos, sparse, color=palette[:n], **bar_kw)
    bars2[best_idx].set_edgecolor("#FFD700")
    bars2[best_idx].set_linewidth(2.5)
    ax_sp.set_xticks(x_pos)
    ax_sp.set_xticklabels(lambda_labels, color="#94A3B8")
    ax_sp.set_ylim(0, max(sparse) * 1.2 + 5)
    ax_sp.set_ylabel("Sparsity Level (%)", color="#94A3B8")
    ax_sp.set_xlabel("Lambda", color="#94A3B8")
    ax_sp.set_title("Gate Sparsity vs Lambda", color="#E2E8F0", fontweight="bold")
    ax_sp.tick_params(colors="#94A3B8")
    ax_sp.grid(axis="y", alpha=0.2, color="#475569")
    for spine in ax_sp.spines.values():
        spine.set_edgecolor("#334155")
    for bar, s in zip(bars2, sparse):
        ax_sp.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f"{s:.1f}%", ha="center", va="bottom",
            color="#E2E8F0", fontsize=9, fontweight="bold",
        )

    fig.suptitle(
        "Self-Pruning Neural Network — Gate Value Analysis (CIFAR-10)",
        color="#F1F5F9", fontsize=15, fontweight="bold", y=1.01,
    )

    out_path = output_dir / "gate_distribution_analysis.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n[Plot] Saved -> {out_path}")
    return out_path


def plot_training_curves(results, output_dir):
    palette = ["#4FC3F7", "#81C784", "#FFB74D", "#F06292"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0F172A")
    for ax in axes:
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#94A3B8")
        ax.grid(alpha=0.15, color="#475569")
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")

    for i, r in enumerate(results):
        epochs = [h["epoch"] for h in r["history"]]
        t_accs = [h["test_acc"] for h in r["history"]]
        spars = [h["sparsity"] for h in r["history"]]
        color = palette[i % len(palette)]
        label = f"lambda={r['lambda']}"

        axes[0].plot(epochs, t_accs, marker="o", color=color, label=label, linewidth=2)
        axes[1].plot(epochs, spars, marker="s", color=color, label=label, linewidth=2)

    axes[0].set_title("Test Accuracy over Epochs", color="#E2E8F0", fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#94A3B8")
    axes[0].set_ylabel("Test Accuracy (%)", color="#94A3B8")
    axes[0].legend(framealpha=0.3, labelcolor="#E2E8F0", facecolor="#0F172A")

    axes[1].set_title("Gate Sparsity over Epochs", color="#E2E8F0", fontweight="bold")
    axes[1].set_xlabel("Epoch", color="#94A3B8")
    axes[1].set_ylabel("Sparsity Level (%)", color="#94A3B8")
    axes[1].legend(framealpha=0.3, labelcolor="#E2E8F0", facecolor="#0F172A")

    fig.suptitle(
        "Training Dynamics — Self-Pruning Network (CIFAR-10)",
        color="#F1F5F9", fontsize=14, fontweight="bold",
    )

    out_path = output_dir / "training_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Plot] Saved -> {out_path}")
    return out_path


def generate_markdown_report(results, best_idx, plot_path, curves_path, output_dir):
    best = results[best_idx]
    table_rows = "\n".join(
        f"| {r['lambda']} | {r['accuracy']:.2f}% | {r['sparsity_level']:.2f}% |"
        for r in results
    )

    report = f"""# Self-Pruning Neural Network — Results Report
**Dataset**: CIFAR-10  
**Architecture**: 4-layer MLP with PrunableLinear gates  
**Generated**: {time.strftime("%Y-%m-%d %H:%M:%S")}

## Results

| Lambda | Test Accuracy | Sparsity Level (%) |
|:---:|:---:|:---:|
{table_rows}

Best Model: lambda = {best['lambda']} — Accuracy: {best['accuracy']:.2f}%, Sparsity: {best['sparsity_level']:.2f}%

## Plots

- gate_distribution_analysis.png — gate value histograms and accuracy/sparsity bar charts
- training_curves.png — test accuracy and sparsity over training epochs

## How to View

Open the outputs/ folder and open the PNG files directly.
"""

    out_path = output_dir / "analytical_report.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"[Report] Saved -> {out_path}")
    return out_path


def get_args():
    """Parse command-line arguments so the script can be configured without
    editing source code."""
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network — CIFAR-10 experiment sweep",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--epochs", type=int, default=60, metavar="N",
        help="Number of training epochs per experiment",
    )
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=[0.0, 0.1, 0.5], metavar="L",
        help="Sparsity regularisation weights (lambda values) to sweep",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256, metavar="N",
        help="Mini-batch size",
    )
    parser.add_argument(
        "--lr", type=float, default=3e-3,
        help="Initial learning rate for AdamW",
    )
    parser.add_argument(
        "--data-dir", type=str, default="./data", metavar="DIR",
        help="Directory to store CIFAR-10 data",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./outputs", metavar="DIR",
        help="Directory to save plots, reports, and JSON results",
    )
    parser.add_argument(
        "--workers", type=int, default=2, metavar="N",
        help="Number of DataLoader worker processes",
    )
    parser.add_argument(
        "--seed", type=int, default=42, metavar="N",
        help="Global random seed for reproducibility",
    )
    return parser.parse_args()


def main():
    args = get_args()

    # Apply seed from CLI
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device()
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Config] Epochs: {args.epochs}  |  Lambdas: {args.lambdas}")
    print(f"[Config] Batch size: {args.batch_size}  |  LR: {args.lr}  |  Seed: {args.seed}")

    print("\n[Data] Loading CIFAR-10 ...")
    train_loader, test_loader = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    results = []
    for lam in args.lambdas:
        r = run_experiment(
            lambda_sparse=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
        )
        results.append(r)

    best_idx = max(range(len(results)), key=lambda i: results[i]["accuracy"])
    print(f"\n[Summary] Best lambda = {results[best_idx]['lambda']} "
          f"(Acc={results[best_idx]['accuracy']:.2f}%, "
          f"Sparsity={results[best_idx]['sparsity_level']:.2f}%)")

    plot_path = plot_gate_distributions(results, best_idx, output_dir)
    curves_path = plot_training_curves(results, output_dir)
    report_path = generate_markdown_report(
        results, best_idx, plot_path, curves_path, output_dir
    )

    summary = [
        {
            "lambda": r["lambda"],
            "accuracy": round(r["accuracy"], 4),
            "sparsity_level": round(r["sparsity_level"], 4),
            "elapsed_s": round(r["elapsed_s"], 1),
        }
        for r in results
    ]
    json_path = output_dir / "results_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"[JSON]   Saved -> {json_path}")

    print("\n" + "=" * 60)
    print(" FINAL RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Lambda':>10}  {'Test Acc':>12}  {'Sparsity':>12}")
    print("-" * 40)
    for r in results:
        marker = " [BEST]" if r["lambda"] == results[best_idx]["lambda"] else ""
        print(
            f"{r['lambda']:>10}  "
            f"{r['accuracy']:>11.2f}%  "
            f"{r['sparsity_level']:>11.2f}%"
            f"{marker}"
        )
    print("=" * 60)
    print(f"\nOutputs written to: {output_dir.resolve()}")
    print(f"  gate_distribution_analysis.png")
    print(f"  training_curves.png")
    print(f"  analytical_report.md")
    print(f"  results_summary.json")


if __name__ == "__main__":
    main()
