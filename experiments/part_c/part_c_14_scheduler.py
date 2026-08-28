import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# ============================================================
# PART C.14 — LEARNING RATE SCHEDULER
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

TRAIN_DIR = os.path.join(
    PROJECT_ROOT, "data", "raw", "NEU-DET", "train", "images"
)

VAL_DIR = os.path.join(
    PROJECT_ROOT, "data", "raw", "NEU-DET", "validation", "images"
)

FIGURE_DIR = os.path.join(
    PROJECT_ROOT, "results", "figures"
)

METRIC_DIR = os.path.join(
    PROJECT_ROOT, "results", "metrics"
)

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(METRIC_DIR, exist_ok=True)


# ============================================================
# SETTINGS — BEST C.12 CONFIGURATION
# ============================================================

BATCH_SIZE = 32
LEARNING_RATE = 0.01
EPOCHS = 15

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("PART C.14 — LEARNING RATE SCHEDULER")
print("=" * 70)

print(f"Device: {device}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print("Scheduler: StepLR")
print("Step size: 5 epochs")
print("Gamma: 0.5")


# ============================================================
# DATA
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# CNN MODEL
# ============================================================

class DefectCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, padding=1
        )

        self.relu1 = nn.ReLU()

        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        self.relu2 = nn.ReLU()

        self.pool2 = nn.MaxPool2d(2, 2)

        self.flatten = nn.Flatten()

        self.fc = nn.Linear(
            64 * 50 * 50,
            6
        )

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.flatten(x)

        x = self.fc(x)

        return x


# ============================================================
# MODEL, LOSS, OPTIMIZER
# ============================================================

model = DefectCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE
)

# Learning-rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=5,
    gamma=0.5
)


# ============================================================
# TRAINING
# ============================================================

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

learning_rates = []


print("\n" + "=" * 70)
print("TRAINING WITH STEPLR")
print("=" * 70)


for epoch in range(EPOCHS):

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predictions = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()

    train_loss = running_loss / len(train_dataset)

    train_accuracy = (
        100.0 * correct / total
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            val_running_loss += (
                loss.item() * images.size(0)
            )

            _, predictions = torch.max(
                outputs,
                1
            )

            val_total += labels.size(0)

            val_correct += (
                predictions == labels
            ).sum().item()

    val_loss = (
        val_running_loss /
        len(val_dataset)
    )

    val_accuracy = (
        100.0 * val_correct /
        val_total
    )


    # --------------------------------------------------------
    # RECORD RESULTS
    # --------------------------------------------------------

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(
        train_accuracy
    )

    val_accuracies.append(
        val_accuracy
    )

    current_lr = optimizer.param_groups[0]["lr"]

    learning_rates.append(current_lr)


    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Acc: {val_accuracy:.2f}% | "
        f"LR: {current_lr:.6f}"
    )


    # --------------------------------------------------------
    # UPDATE LEARNING RATE
    # --------------------------------------------------------

    scheduler.step()


# ============================================================
# RESULTS
# ============================================================

best_val_accuracy = max(val_accuracies)

best_epoch = (
    val_accuracies.index(best_val_accuracy) + 1
)

final_val_accuracy = val_accuracies[-1]

print("\n" + "=" * 70)
print("C.14 RESULTS")
print("=" * 70)

print(
    f"Best validation accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print(
    f"Best epoch: {best_epoch}"
)

print(
    f"Final validation accuracy: "
    f"{final_val_accuracy:.2f}%"
)

print(
    f"Final learning rate: "
    f"{learning_rates[-1]:.6f}"
)

print("\nC.12 baseline best validation accuracy: 71.39%")


if best_val_accuracy > 71.39:
    print(
        "StepLR improved the best validation accuracy."
    )
else:
    print(
        "StepLR did not improve the best validation accuracy."
    )


# ============================================================
# SAVE METRICS
# ============================================================

metric_path = os.path.join(
    METRIC_DIR,
    "part_c_14_scheduler_results.txt"
)

with open(metric_path, "w") as f:

    f.write("PART C.14 — LEARNING RATE SCHEDULER\n")
    f.write("=" * 60 + "\n\n")

    f.write(
        f"Learning rate: {LEARNING_RATE}\n"
    )

    f.write(
        f"Batch size: {BATCH_SIZE}\n"
    )

    f.write(
        f"Epochs: {EPOCHS}\n"
    )

    f.write(
        "Scheduler: StepLR\n"
    )

    f.write(
        "Step size: 5\n"
    )

    f.write(
        "Gamma: 0.5\n\n"
    )

    f.write(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.2f}%\n"
    )

    f.write(
        f"Best epoch: {best_epoch}\n"
    )

    f.write(
        f"Final validation accuracy: "
        f"{final_val_accuracy:.2f}%\n"
    )

    f.write(
        f"C.12 baseline best validation accuracy: "
        f"71.39%\n"
    )

    f.write("\nEpoch Results\n")
    f.write("-" * 60 + "\n")

    for i in range(EPOCHS):

        f.write(
            f"Epoch {i + 1:02d}: "
            f"Train Loss={train_losses[i]:.4f}, "
            f"Val Loss={val_losses[i]:.4f}, "
            f"Train Acc={train_accuracies[i]:.2f}%, "
            f"Val Acc={val_accuracies[i]:.2f}%, "
            f"LR={learning_rates[i]:.6f}\n"
        )


# ============================================================
# PLOT 1 — LOSS CURVES
# ============================================================

epochs = range(1, EPOCHS + 1)

plt.figure(figsize=(9, 6))

plt.plot(
    epochs,
    train_losses,
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs,
    val_losses,
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "C.14 — StepLR Training and Validation Loss"
)

plt.legend()
plt.grid(True)

loss_path = os.path.join(
    FIGURE_DIR,
    "part_c_14_scheduler_loss_curve.png"
)

plt.savefig(
    loss_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# PLOT 2 — ACCURACY CURVES
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    epochs,
    train_accuracies,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracies,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.title(
    "C.14 — StepLR Training and Validation Accuracy"
)

plt.legend()
plt.grid(True)

accuracy_path = os.path.join(
    FIGURE_DIR,
    "part_c_14_scheduler_accuracy_curve.png"
)

plt.savefig(
    accuracy_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# PLOT 3 — LEARNING RATE
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    epochs,
    learning_rates,
    marker="o"
)

plt.xlabel("Epoch")
plt.ylabel("Learning Rate")

plt.title(
    "C.14 — StepLR Learning Rate Schedule"
)

plt.grid(True)

lr_path = os.path.join(
    FIGURE_DIR,
    "part_c_14_learning_rate_curve.png"
)

plt.savefig(
    lr_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# COMPLETED
# ============================================================

print("\nResults saved to:")
print(metric_path)

print("\nGraphs saved to:")
print(loss_path)
print(accuracy_path)
print(lr_path)

print("\n" + "=" * 70)
print("PART C.14 COMPLETED")
print("=" * 70)