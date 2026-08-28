import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

TRAIN_DIR = os.path.join(
    PROJECT_ROOT, "data", "raw", "NEU-DET", "train", "images"
)

VAL_DIR = os.path.join(
    PROJECT_ROOT, "data", "raw", "NEU-DET", "validation", "images"
)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)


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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DefectCNN().to(device)

# Load the trained model from A.4
model_path = os.path.join(
    PROJECT_ROOT, "results", "models", "part_a_4_cnn.pth"
)

model.load_state_dict(torch.load(model_path, map_location=device))

criterion = nn.CrossEntropyLoss()

# Re-run the 15 epochs to record curves
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_losses = []
val_losses = []
train_accs = []
val_accs = []

epochs = 15

for epoch in range(epochs):

    model.train()

    running_loss = 0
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

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total

    model.eval()

    val_loss_total = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss_total += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss = val_loss_total / len(val_loader)
    val_accuracy = 100 * val_correct / val_total

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_accuracy)
    val_accs.append(val_accuracy)

    print(
        f"Epoch [{epoch+1:02d}/15] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Acc: {val_accuracy:.2f}%"
    )


# Save loss curve
os.makedirs(
    os.path.join(PROJECT_ROOT, "results", "figures"),
    exist_ok=True
)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 16), train_losses, label="Training Loss")
plt.plot(range(1, 16), val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid()
plt.savefig(
    os.path.join(
        PROJECT_ROOT,
        "results",
        "figures",
        "part_a_5_loss_curve.png"
    ),
    dpi=300,
    bbox_inches="tight"
)
plt.close()


# Save accuracy curve
plt.figure(figsize=(8, 5))
plt.plot(range(1, 16), train_accs, label="Training Accuracy")
plt.plot(range(1, 16), val_accs, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid()
plt.savefig(
    os.path.join(
        PROJECT_ROOT,
        "results",
        "figures",
        "part_a_5_accuracy_curve.png"
    ),
    dpi=300,
    bbox_inches="tight"
)
plt.close()


print("\nPART A.5 COMPLETED")
print("Loss curve saved to results/figures/part_a_5_loss_curve.png")
print("Accuracy curve saved to results/figures/part_a_5_accuracy_curve.png")