import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

VAL_DIR = os.path.join(
    PROJECT_ROOT, "data", "raw", "NEU-DET", "validation", "images"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT, "results", "models", "part_a_4_cnn.pth"
)

FIGURES_DIR = os.path.join(
    PROJECT_ROOT, "results", "figures"
)

os.makedirs(FIGURES_DIR, exist_ok=True)


# ================================================================
# DATA
# ================================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False
)


# ================================================================
# MODEL
# ================================================================

class DefectCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * 50 * 50, 6)

    def forward(self, x):

        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))

        x = self.flatten(x)

        return self.fc(x)


# ================================================================
# LOAD MODEL
# ================================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = DefectCNN().to(device)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.eval()


# ================================================================
# PREDICTIONS
# ================================================================

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.cpu().numpy())


# ================================================================
# EVALUATION
# ================================================================

print("=" * 70)
print("PART A.6 — PER-CLASS EVALUATION")
print("=" * 70)

print("\nClassification Report:\n")

report = classification_report(
    all_labels,
    all_predictions,
    target_names=dataset.classes,
    digits=4
)

print(report)


# ================================================================
# CONFUSION MATRIX
# ================================================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print("Confusion Matrix:")
print(dataset.classes)
print(cm)


# ================================================================
# CONFUSION MATRIX GRAPH
# ================================================================

plt.figure(figsize=(8, 6))

plt.imshow(cm)

plt.title("NEU Surface Defect Classification - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")

plt.xticks(
    range(len(dataset.classes)),
    dataset.classes,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(dataset.classes)),
    dataset.classes
)

for i in range(len(dataset.classes)):
    for j in range(len(dataset.classes)):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

cm_path = os.path.join(
    FIGURES_DIR,
    "part_a_6_confusion_matrix.png"
)

plt.savefig(cm_path, dpi=300)
plt.close()


# ================================================================
# F1 SCORES
# ================================================================

report_dict = classification_report(
    all_labels,
    all_predictions,
    target_names=dataset.classes,
    output_dict=True
)

f1_scores = {
    cls: report_dict[cls]["f1-score"]
    for cls in dataset.classes
}

lowest_class = min(
    f1_scores,
    key=f1_scores.get
)

print("\nF1 scores:")

for cls, score in f1_scores.items():
    print(f"{cls:20s}: {score:.4f}")

print(
    f"\nLowest F1 score: "
    f"{lowest_class} ({f1_scores[lowest_class]:.4f})"
)


# ================================================================
# F1 SCORE GRAPH
# ================================================================

plt.figure(figsize=(9, 6))

plt.bar(
    dataset.classes,
    list(f1_scores.values())
)

plt.title("F1 Score by Defect Class")
plt.xlabel("Defect Class")
plt.ylabel("F1 Score")

plt.ylim(0, 1.0)

plt.xticks(
    rotation=45,
    ha="right"
)

for i, score in enumerate(f1_scores.values()):
    plt.text(
        i,
        score + 0.02,
        f"{score:.3f}",
        ha="center"
    )

plt.tight_layout()

f1_path = os.path.join(
    FIGURES_DIR,
    "part_a_6_f1_scores.png"
)

plt.savefig(f1_path, dpi=300)
plt.close()


# ================================================================
# CRAZING ↔ PATCHES
# ================================================================

crazing_idx = dataset.class_to_idx["crazing"]
patches_idx = dataset.class_to_idx["patches"]

crazing_to_patches = cm[crazing_idx][patches_idx]
patches_to_crazing = cm[patches_idx][crazing_idx]

print("\nCrazing ↔ Patches confusion:")

print(
    f"Crazing predicted as patches: "
    f"{crazing_to_patches}"
)

print(
    f"Patches predicted as crazing: "
    f"{patches_to_crazing}"
)


# ================================================================
# OUTPUT
# ================================================================

print("\nGraphs saved to:")

print(cm_path)
print(f1_path)

print("\nPART A.6 COMPLETED")