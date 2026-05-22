"""
train.py
--------
End-to-end training script for TileClassifierCNN.

Usage
-----
    python src/train.py                        # train with defaults
    python src/train.py --epochs 30 --lr 0.001

The script:
  1. Downloads CIFAR-10 automatically (≈170 MB, one-time)
  2. Applies data augmentation to the training set
  3. Trains with Adam + cosine LR annealing
  4. Saves the best checkpoint to checkpoints/best_model.pth
  5. Saves a loss/accuracy plot to results/training_curves.png
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from model import TileClassifierCNN


# ── CIFAR-10 class names (mirrors reCAPTCHA object categories) ───────────────
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def get_dataloaders(data_dir: str, batch_size: int, val_split: float = 0.1):
    """
    Download CIFAR-10 and return train / val / test DataLoaders.

    Augmentation strategy
    ---------------------
    Training:   RandomHorizontalFlip + RandomCrop(pad=4)
                → teaches the model that object identity doesn't depend on
                  exact position or mirror orientation (critical for tile
                  classification where objects appear at varied positions)
    Val / Test: Only normalise — no augmentation, so metrics are unbiased.

    Normalisation values are the CIFAR-10 channel-wise mean and std,
    pre-computed from the full 50,000-image training set.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    full_train = datasets.CIFAR10(data_dir, train=True,  download=True, transform=train_transform)
    test_set   = datasets.CIFAR10(data_dir, train=False, download=True, transform=eval_transform)

    # Hold out a validation slice from the training set
    val_size   = int(len(full_train) * val_split)
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(full_train, [train_size, val_size],
                                      generator=torch.Generator().manual_seed(42))

    # Validation set should use eval transforms — rebuild without augmentation
    val_set.dataset = datasets.CIFAR10(data_dir, train=True, download=False, transform=eval_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    """Run one full pass over `loader`. Returns (avg_loss, accuracy)."""
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss   = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += images.size(0)

    return total_loss / total, correct / total


def save_curves(history: dict, save_path: str):
    """Plot and save training/validation loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"],   label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"],   label="Val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Curves saved → {save_path}")


def train(args):
    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Dirs ──────────────────────────────────────────────────────────────────
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results",     exist_ok=True)
    os.makedirs("data",        exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\nLoading data...")
    train_loader, val_loader, test_loader = get_dataloaders(
        "data", batch_size=args.batch_size
    )
    print(f"  Train batches: {len(train_loader)} | "
          f"Val batches: {len(val_loader)} | "
          f"Test batches: {len(test_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TileClassifierCNN(num_classes=10).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── Training loop ─────────────────────────────────────────────────────────
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    print()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, None,      device, training=False)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs}  |  "
              f"Train loss: {train_loss:.4f}  acc: {train_acc:.3f}  |  "
              f"Val loss: {val_loss:.4f}  acc: {val_acc:.3f}  |  "
              f"{elapsed:.1f}s")

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "val_acc":    val_acc,
                "args":       vars(args),
            }, "checkpoints/best_model.pth")
            print(f"           ✓ New best val acc: {val_acc:.3f} — checkpoint saved")

    # ── Final test evaluation ─────────────────────────────────────────────────
    checkpoint = torch.load("checkpoints/best_model.pth", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_acc = run_epoch(model, test_loader, criterion, None, device, training=False)
    print(f"\nTest accuracy (best checkpoint, epoch {checkpoint['epoch']}): {test_acc:.4f}")

    # ── Save curves ───────────────────────────────────────────────────────────
    save_curves(history, "results/training_curves.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TileClassifierCNN on CIFAR-10")
    parser.add_argument("--epochs",     type=int,   default=20,    help="Number of training epochs")
    parser.add_argument("--batch_size", type=int,   default=128,   help="Batch size")
    parser.add_argument("--lr",         type=float, default=3e-4,  help="Initial learning rate")
    args = parser.parse_args()
    train(args)
