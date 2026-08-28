import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

# Paths
TRAIN_DIR = os.path.join(ROOT, "data", "raw", "NEU-DET", "train", "images")
VAL_DIR = os.path.join(ROOT, "data", "raw", "NEU-DET", "validation", "images")

# Configuration
BATCH_SIZE = 32
EPOCHS = 20
LR = 0.001
INPUT_SIZE = 3 * 200 * 200
HIDDEN_SIZE = 128
NUM_CLASSES = 6

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("PART 0.5 — BATCH NORMALIZATION FOR TRAINING STABILITY")
print("=" * 70)
print(f"Device: {device}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print(f"Learning rate: {LR}")

# Dataset
transform = transforms.ToTensor()

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)


class NeuralNetwork(nn.Module):
    def __init__(self, use_batchnorm=False):
        super().__init__()

        self.fc1 = nn.Linear(INPUT_SIZE, HIDDEN_SIZE)
        self.bn = nn.BatchNorm1d(HIDDEN_SIZE)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

        self.use_batchnorm = use_batchnorm

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.fc1(x)

        if self.use_batchnorm:
            x = self.bn(x)

        x = self.relu(x)
        x = self.fc2(x)

        return x


def train_and_validate(use_batchnorm):

    model = NeuralNetwork(use_batchnorm=use_batchnorm).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR)

    train_losses = []
    val_losses = []

    for epoch in range(EPOCHS):

        # Training
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_running_loss = 0.0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item()

        val_loss = val_running_loss / len(val_loader)
        val_losses.append(val_loss)

        print(
            f"Epoch [{epoch+1:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

    return train_losses, val_losses


# Without BatchNorm
print("\n" + "=" * 70)
print("TRAINING WITHOUT BATCH NORMALIZATION")
print("=" * 70)

train_no_bn, val_no_bn = train_and_validate(False)


# With BatchNorm
print("\n" + "=" * 70)
print("TRAINING WITH BATCH NORMALIZATION")
print("=" * 70)

train_bn, val_bn = train_and_validate(True)


# Final comparison
print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(f"Without BatchNorm final validation loss: {val_no_bn[-1]:.4f}")
print(f"With BatchNorm final validation loss:    {val_bn[-1]:.4f}")

difference = val_no_bn[-1] - val_bn[-1]

print(f"Validation loss difference:              {difference:.4f}")

if difference > 0:
    print("BatchNorm produced a lower validation loss.")
elif difference < 0:
    print("BatchNorm produced a higher validation loss.")
else:
    print("Both models produced the same validation loss.")


# Save results
os.makedirs(os.path.join(ROOT, "results", "metrics"), exist_ok=True)

results_file = os.path.join(
    ROOT,
    "results",
    "metrics",
    "part0_5_batchnorm_results.txt"
)

with open(results_file, "w") as f:
    f.write("PART 0.5 — BATCH NORMALIZATION RESULTS\n")
    f.write("=" * 50 + "\n")
    f.write(f"Without BatchNorm final validation loss: {val_no_bn[-1]:.4f}\n")
    f.write(f"With BatchNorm final validation loss: {val_bn[-1]:.4f}\n")
    f.write(f"Validation loss difference: {difference:.4f}\n")

print("\nResults saved to:")
print(results_file)

print("\n" + "=" * 70)
print("PART 0.5 COMPLETED")
print("=" * 70)