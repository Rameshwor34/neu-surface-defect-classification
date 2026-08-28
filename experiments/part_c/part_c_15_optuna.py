import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import optuna
import matplotlib.pyplot as plt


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

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "metrics")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 15
NUM_CLASSES = 6

# C.12 reference
GRID_BEST_ACCURACY = 71.39


print("=" * 70)
print("PART C.15 — BAYESIAN OPTIMIZATION WITH OPTUNA")
print("=" * 70)

print(f"Device: {device}")
print("Learning rate range: 1e-4 to 1e-1")
print("Batch size range: 8 to 64")
print(f"Epochs per trial: {EPOCHS}")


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


# ============================================================
# MODEL
# ============================================================

class DefectCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 32, 3, padding=1
        )

        self.relu1 = nn.ReLU()

        self.pool1 = nn.MaxPool2d(
            2, 2
        )

        self.conv2 = nn.Conv2d(
            32, 64, 3, padding=1
        )

        self.relu2 = nn.ReLU()

        self.pool2 = nn.MaxPool2d(
            2, 2
        )

        self.flatten = nn.Flatten()

        self.fc = nn.Linear(
            64 * 50 * 50,
            NUM_CLASSES
        )

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.flatten(x)

        return self.fc(x)


# ============================================================
# OBJECTIVE
# ============================================================

def objective(trial):

    lr = trial.suggest_float(
        "lr",
        1e-4,
        1e-1,
        log=True
    )

    batch_size = trial.suggest_categorical(
        "batch_size",
        [8, 16, 32, 64]
    )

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

    model = DefectCNN().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    best_val_accuracy = 0.0

    for epoch in range(EPOCHS):

        # -------------------------
        # TRAIN
        # -------------------------

        model.train()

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

        # -------------------------
        # VALIDATION
        # -------------------------

        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                predictions = torch.argmax(
                    outputs,
                    dim=1
                )

                total += labels.size(0)

                correct += (
                    predictions == labels
                ).sum().item()

        val_accuracy = (
            100.0 * correct / total
        )

        best_val_accuracy = max(
            best_val_accuracy,
            val_accuracy
        )

        trial.report(
            val_accuracy,
            epoch
        )

        if trial.should_prune():

            raise optuna.exceptions.TrialPruned()

    print(
        f"Trial {trial.number + 1:02d} | "
        f"LR: {lr:.6f} | "
        f"Batch: {batch_size} | "
        f"Best Val Acc: {best_val_accuracy:.2f}%"
    )

    return best_val_accuracy


# ============================================================
# OPTUNA SEARCH
# ============================================================

print("\n" + "=" * 70)
print("STARTING OPTUNA SEARCH")
print("=" * 70)

study = optuna.create_study(
    direction="maximize"
)

study.optimize(
    objective,
    n_trials=10
)


# ============================================================
# COLLECT TRIAL RESULTS
# ============================================================

completed_trials = [
    trial
    for trial in study.trials
    if trial.state == optuna.trial.TrialState.COMPLETE
]

trial_numbers = [
    trial.number + 1
    for trial in completed_trials
]

trial_accuracies = [
    trial.value
    for trial in completed_trials
]


# ============================================================
# BEST RESULT
# ============================================================

best_trial = study.best_trial

best_lr = best_trial.params["lr"]
best_batch_size = best_trial.params["batch_size"]
best_accuracy = best_trial.value

difference = (
    best_accuracy -
    GRID_BEST_ACCURACY
)


print("\n" + "=" * 70)
print("C.15 RESULTS")
print("=" * 70)

print(f"Best trial: {best_trial.number + 1}")

print(
    f"Best learning rate: "
    f"{best_lr:.6f}"
)

print(
    f"Best batch size: "
    f"{best_batch_size}"
)

print(
    f"Optuna best validation accuracy: "
    f"{best_accuracy:.2f}%"
)

print(
    f"C.12 grid-search best validation accuracy: "
    f"{GRID_BEST_ACCURACY:.2f}%"
)

print(
    f"Difference: "
    f"{difference:+.2f} percentage points"
)

if best_accuracy > GRID_BEST_ACCURACY:

    print(
        "✓ Optuna found a better combination "
        "than grid search."
    )

elif best_accuracy < GRID_BEST_ACCURACY:

    print(
        "Optuna did not find a better combination "
        "than grid search."
    )

else:

    print(
        "Optuna matched the grid-search result."
    )


# ============================================================
# OPTUNA TRIAL CURVE
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    trial_numbers,
    trial_accuracies,
    marker="o",
    label="Optuna trial validation accuracy"
)

plt.axhline(
    y=GRID_BEST_ACCURACY,
    linestyle="--",
    label="C.12 Grid Search Best (71.39%)"
)

plt.xlabel("Optuna Trial")
plt.ylabel("Best Validation Accuracy (%)")

plt.title(
    "C.15 — Optuna Bayesian Optimization vs Grid Search"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

graph_path = os.path.join(
    FIGURES_DIR,
    "part_c_15_optuna_comparison.png"
)

plt.savefig(
    graph_path,
    dpi=300
)

plt.close()


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = os.path.join(
    RESULTS_DIR,
    "part_c_15_optuna_results.txt"
)

with open(results_path, "w") as f:

    f.write(
        "PART C.15 — BAYESIAN OPTIMIZATION WITH OPTUNA\n"
    )

    f.write("=" * 60 + "\n\n")

    f.write(
        "OPTUNA TRIAL RESULTS\n"
    )

    f.write("-" * 60 + "\n")

    for trial in completed_trials:

        f.write(
            f"Trial {trial.number + 1}: "
            f"LR={trial.params['lr']:.6f}, "
            f"Batch Size={trial.params['batch_size']}, "
            f"Best Val Accuracy={trial.value:.2f}%\n"
        )

    f.write("\n")

    f.write(
        f"Best learning rate: {best_lr:.6f}\n"
    )

    f.write(
        f"Best batch size: {best_batch_size}\n"
    )

    f.write(
        f"Optuna best validation accuracy: "
        f"{best_accuracy:.2f}%\n"
    )

    f.write(
        f"C.12 grid-search best validation accuracy: "
        f"{GRID_BEST_ACCURACY:.2f}%\n"
    )

    f.write(
        f"Difference: "
        f"{difference:+.2f} percentage points\n\n"
    )

    if best_accuracy > GRID_BEST_ACCURACY:

        f.write(
            "Conclusion: Optuna found a better "
            "combination than grid search.\n"
        )

    elif best_accuracy < GRID_BEST_ACCURACY:

        f.write(
            "Conclusion: Optuna did not find a better "
            "combination than grid search.\n"
        )

    else:

        f.write(
            "Conclusion: Optuna matched the "
            "grid-search result.\n"
        )


print("\nResults saved to:")
print(results_path)

print("\nComparison graph saved to:")
print(graph_path)

print("\n" + "=" * 70)
print("PART C.15 COMPLETED")
print("=" * 70)