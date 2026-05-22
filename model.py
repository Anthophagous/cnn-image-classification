"""
model.py
--------
CNN architecture for image tile classification.

Design notes
------------
- Three convolutional blocks (Conv → BN → ReLU → MaxPool) progressively
  extract spatial features from 32×32 input tiles.
- Batch normalisation stabilises training and reduces sensitivity to learning rate.
- Dropout (p=0.5) before the final layer guards against overfitting on small datasets.
- The classifier head is intentionally kept simple so the convolutional backbone
  does the heavy lifting — a pattern that transfers well to medical imaging tasks.
"""

import torch
import torch.nn as nn


class TileClassifierCNN(nn.Module):
    """
    CNN for classifying small image tiles (32×32 RGB).

    Architecture
    ------------
    Input:  (N, 3, 32, 32)
    Block 1: Conv(3→32, 3×3) → BN → ReLU → MaxPool(2×2)  →  (N, 32, 16, 16)
    Block 2: Conv(32→64, 3×3) → BN → ReLU → MaxPool(2×2) →  (N, 64,  8,  8)
    Block 3: Conv(64→128, 3×3) → BN → ReLU → MaxPool(2×2) → (N, 128, 4,  4)
    Flatten → FC(2048→256) → ReLU → Dropout(0.5) → FC(256→num_classes)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                         # 16×16

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                         # 8×8

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                         # 4×4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = TileClassifierCNN(num_classes=10)
    print(model)
    print(f"\nTrainable parameters: {count_parameters(model):,}")

    # Quick shape check
    dummy = torch.zeros(4, 3, 32, 32)
    out = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}")   # should be (4, 10)
