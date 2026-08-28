import os
import csv
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ============================================================
# PATHS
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

METRICS_DIR = os.path.join(
    PROJECT_ROOT, "results", "metrics"
)

FIGURES_DIR = os.path.join(
    PROJECT_ROOT, "results", "figures"
)

os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ============================================================
# DATA
# ============================================================

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomCrop(180),
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])


train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)


# ============================================================
# MODEL
# Augmentation + BatchNorm + Dropout
# ============================================================

class ProductionCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, padding=1
        )

        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.flatten = nn.Flatten()

        self.dropout = nn.Dropout(0.4)

        self.fc = nn.Linear(
            64 * 50 * 50,
            6
        )

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.flatten(x)

        x = self.dropout(x)

        return self.fc(x)


# ============================================================
# TRAIN ONE CONFIGURATION
# ============================================================

def train_configuration(
    learning_rate,
    batch_size,
    epochs=15
):

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ProductionCNN().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    val_accuracies = []
    train_losses = []
    val_losses = []

    print("\n" + "=" * 70)
    print(
        f"LR = {learning_rate} | "
        f"Batch Size = {batch_size}"
    )
    print("=" * 70)

    for epoch in range(epochs):

        # ---------------- TRAIN ----------------

        model.train()

        running_loss = 0.0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * images.size(0)
            )

            total += labels.size(0)

        train_loss = running_loss / total


        # ---------------- VALIDATION ----------------

        model.eval()

        val_running_loss = 0.0
        correct = 0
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

                correct += (
                    predictions == labels
                ).sum().item()

                val_total += labels.size(0)

        val_loss = (
            val_running_loss / val_total
        )

        val_accuracy = (
            100 * correct / val_total
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        print(
            f"Epoch [{epoch + 1:02d}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.2f}%"
        )

    best_val_accuracy = max(val_accuracies)

    final_val_accuracy = val_accuracies[-1]

    return (
        best_val_accuracy,
        final_val_accuracy,
        train_losses,
        val_losses,
        val_accuracies
    )


# ============================================================
# GRID SEARCH
# ============================================================

print("=" * 70)
print("PART C.12 — GRID SEARCH")
print("=" * 70)

print("Device:", "cuda" if torch.cuda.is_available() else "cpu")

learning_rates = [
    0.001,
    0.01
]

batch_sizes = [
    16,
    32
]

results = []

best_result = None


for lr in learning_rates:

    for batch_size in batch_sizes:

        (
            best_acc,
            final_acc,
            train_losses,
            val_losses,
            val_accuracies
        ) = train_configuration(
            learning_rate=lr,
            batch_size=batch_size
        )

        result = {
            "learning_rate": lr,
            "batch_size": batch_size,
            "best_validation_accuracy": best_acc,
            "final_validation_accuracy": final_acc
        }

        results.append(result)

        if (
            best_result is None
            or best_acc >
            best_result["best_validation_accuracy"]
        ):
            best_result = result


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("GRID SEARCH RESULTS")
print("=" * 70)

print(
    f"{'Learning Rate':<18}"
    f"{'Batch Size':<15}"
    f"{'Best Val Acc':<18}"
    f"{'Final Val Acc':<18}"
)

for result in results:

    print(
        f"{result['learning_rate']:<18}"
        f"{result['batch_size']:<15}"
        f"{result['best_validation_accuracy']:<18.2f}"
        f"{result['final_validation_accuracy']:<18.2f}"
    )


print("\nBest configuration:")

print(
    f"Learning rate: "
    f"{best_result['learning_rate']}"
)

print(
    f"Batch size: "
    f"{best_result['batch_size']}"
)

print(
    f"Best validation accuracy: "
    f"{best_result['best_validation_accuracy']:.2f}%"
)


# ============================================================
# SAVE CSV
# ============================================================

csv_path = os.path.join(
    METRICS_DIR,
    "part_c_12_grid_search.csv"
)

with open(
    csv_path,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "learning_rate",
            "batch_size",
            "best_validation_accuracy",
            "final_validation_accuracy"
        ]
    )

    writer.writeheader()

    writer.writerows(results)


# ============================================================
# GRAPH
# ============================================================

labels = [
    f"LR={r['learning_rate']}\nBS={r['batch_size']}"
    for r in results
]

accuracies = [
    r["best_validation_accuracy"]
    for r in results
]

plt.figure(figsize=(9, 6))

plt.bar(
    labels,
    accuracies
)

plt.xlabel("Hyperparameter Combination")
plt.ylabel("Best Validation Accuracy (%)")
plt.title("C.12 Grid Search Results")

plt.tight_layout()

figure_path = os.path.join(
    FIGURES_DIR,
    "part_c_12_grid_search.png"
)

plt.savefig(
    figure_path,
    dpi=300
)

plt.close()


print("\nResults saved to:")
print(csv_path)

print("\nGraph saved to:")
print(figure_path)

print("\nPART C.12 COMPLETED")