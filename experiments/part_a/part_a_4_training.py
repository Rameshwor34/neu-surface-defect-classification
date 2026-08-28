import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ================================================================
# PART A.4 — CNN TRAINING LOOP
# ================================================================

print("=" * 70)
print("PART A.4 — CNN TRAINING")
print("=" * 70)


# ------------------------------------------------
# 1. Device
# ------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# ------------------------------------------------
# 2. Dataset paths
# ------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

TRAIN_DIR = os.path.join(
    PROJECT_ROOT,
    "data", "raw", "NEU-DET", "train", "images"
)

VAL_DIR = os.path.join(
    PROJECT_ROOT,
    "data", "raw", "NEU-DET", "validation", "images"
)


# ------------------------------------------------
# 3. Image transformations
# ------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ------------------------------------------------
# 4. Load datasets using ImageFolder
# ------------------------------------------------

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=transform
)


print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Classes:", train_dataset.classes)


# ------------------------------------------------
# 5. DataLoaders
# ------------------------------------------------

batch_size = 32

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


print("Batch size:", batch_size)


# ------------------------------------------------
# 6. CNN Model
# ------------------------------------------------

class DefectCNN(nn.Module):

    def __init__(self, num_classes=6):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 32,
            kernel_size=3,
            padding=1
        )

        self.relu1 = nn.ReLU()

        self.pool1 = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.conv2 = nn.Conv2d(
            32, 64,
            kernel_size=3,
            padding=1
        )

        self.relu2 = nn.ReLU()

        self.pool2 = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.flatten = nn.Flatten()

        self.fc = nn.Linear(
            64 * 50 * 50,
            num_classes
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


model = DefectCNN(num_classes=6).to(device)


# ------------------------------------------------
# 7. Loss function and optimizer
# ------------------------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# ------------------------------------------------
# 8. Training configuration
# ------------------------------------------------

epochs = 15

print("Epochs:", epochs)
print("Learning rate:", 0.001)

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)


# ------------------------------------------------
# 9. Training loop
# ------------------------------------------------

for epoch in range(epochs):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0


    # -------------------------------
    # Training batches
    # -------------------------------

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)


        # 1. Clear previous gradients
        optimizer.zero_grad()


        # 2. Forward pass
        outputs = model(images)


        # 3. Calculate CrossEntropyLoss
        loss = criterion(outputs, labels)


        # 4. Backpropagation
        loss.backward()


        # 5. Update model parameters
        optimizer.step()


        # Statistics
        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()


    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total


    # ------------------------------------------------
    # Validation
    # ------------------------------------------------

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()


    val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * val_correct / val_total


    # ------------------------------------------------
    # Print epoch results
    # ------------------------------------------------

    print(
        f"Epoch [{epoch + 1:02d}/{epochs}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.2f}%"
    )


# ------------------------------------------------
# 10. Save trained model
# ------------------------------------------------

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "results", "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "part_a_4_cnn.pth"
)

torch.save(model.state_dict(), MODEL_PATH)


print("\n" + "=" * 70)
print("PART A.4 COMPLETED")
print("=" * 70)

print("Trained model saved to:")
print(MODEL_PATH)