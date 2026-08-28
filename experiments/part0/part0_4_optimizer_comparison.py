import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ============================================================
# PART 0.4 — OPTIMIZER COMPARISON
# ============================================================

print("=" * 70)
print("PART 0.4 — SGD VS SGD WITH MOMENTUM VS ADAM")
print("=" * 70)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

TRAIN_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "NEU-DET",
    "train",
    "images",
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "figures",
)

os.makedirs(RESULTS_DIR, exist_ok=True)


BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

INPUT_SIZE = 3 * 200 * 200
HIDDEN_SIZE = 128
NUM_CLASSES = 6

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {device}")
print(f"Training images directory: {TRAIN_DIR}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print(f"Training images: {len(train_dataset)}")
print(f"Number of classes: {len(train_dataset.classes)}")


# ------------------------------------------------------------
# Simple 2-layer neural network
# ------------------------------------------------------------

class SimpleTwoLayerNN(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        num_classes
    ):
        super().__init__()

        self.fc1 = nn.Linear(
            input_size,
            hidden_size
        )

        self.relu = nn.ReLU()

        self.fc2 = nn.Linear(
            hidden_size,
            num_classes
        )

    def forward(self, x):

        x = x.view(x.size(0), -1)

        x = self.fc1(x)

        x = self.relu(x)

        x = self.fc2(x)

        return x


# ------------------------------------------------------------
# Training function
# ------------------------------------------------------------

def train_model(optimizer_name):

    print()
    print("=" * 70)
    print(f"TRAINING WITH {optimizer_name}")
    print("=" * 70)

    # Create a fresh model for every optimizer
    model = SimpleTwoLayerNN(
        INPUT_SIZE,
        HIDDEN_SIZE,
        NUM_CLASSES
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    # Select optimizer
    if optimizer_name == "SGD":

        optimizer = optim.SGD(
            model.parameters(),
            lr=LEARNING_RATE
        )

    elif optimizer_name == "SGD_Momentum":

        optimizer = optim.SGD(
            model.parameters(),
            lr=LEARNING_RATE,
            momentum=0.9
        )

    elif optimizer_name == "Adam":

        optimizer = optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

    else:
        raise ValueError("Unknown optimizer")

    losses = []

    # Reset GPU peak memory measurement
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = (
            running_loss / len(train_loader)
        )

        losses.append(epoch_loss)

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Loss: {epoch_loss:.4f}"
        )

    # --------------------------------------------------------
    # GPU memory
    # --------------------------------------------------------

    if device.type == "cuda":

        peak_memory_mb = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )

    else:

        peak_memory_mb = 0.0

    print(
        f"Peak GPU memory allocated: "
        f"{peak_memory_mb:.2f} MB"
    )

    return losses, peak_memory_mb


# ------------------------------------------------------------
# Train all three optimizers
# ------------------------------------------------------------

sgd_losses, sgd_memory = train_model("SGD")

momentum_losses, momentum_memory = train_model(
    "SGD_Momentum"
)

adam_losses, adam_memory = train_model("Adam")


# ------------------------------------------------------------
# Final results
# ------------------------------------------------------------

print()
print("=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(
    f"SGD final loss:              "
    f"{sgd_losses[-1]:.4f}"
)

print(
    f"SGD + Momentum final loss:   "
    f"{momentum_losses[-1]:.4f}"
)

print(
    f"Adam final loss:             "
    f"{adam_losses[-1]:.4f}"
)


print()
print("Peak GPU memory:")

print(
    f"SGD:              "
    f"{sgd_memory:.2f} MB"
)

print(
    f"SGD + Momentum:   "
    f"{momentum_memory:.2f} MB"
)

print(
    f"Adam:             "
    f"{adam_memory:.2f} MB"
)


# ------------------------------------------------------------
# Determine fastest convergence
# ------------------------------------------------------------

final_losses = {
    "SGD": sgd_losses[-1],
    "SGD + Momentum": momentum_losses[-1],
    "Adam": adam_losses[-1],
}

fastest_optimizer = min(
    final_losses,
    key=final_losses.get
)

print()
print(
    f"Lowest final loss: "
    f"{fastest_optimizer}"
)


# ------------------------------------------------------------
# Plot loss curves
# ------------------------------------------------------------

epochs = range(1, EPOCHS + 1)

plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    sgd_losses,
    label="SGD"
)

plt.plot(
    epochs,
    momentum_losses,
    label="SGD + Momentum (0.9)"
)

plt.plot(
    epochs,
    adam_losses,
    label="Adam"
)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")

plt.title(
    "Optimizer Comparison — NEU Surface Defect Classification"
)

plt.legend()

plt.grid(True)

plot_path = os.path.join(
    RESULTS_DIR,
    "part0_4_optimizer_comparison.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print()
print("Loss curve saved to:")
print(plot_path)

print()
print("=" * 70)
print("PART 0.4 COMPLETED")
print("=" * 70)