import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = r"data\raw\NEU-DET\train\images"

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# DATASET
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# ============================================================
# MODEL
# ============================================================

class SimpleTwoLayerNN(nn.Module):

    def __init__(self, activation="relu"):
        super().__init__()

        self.fc1 = nn.Linear(3 * 200 * 200, 128)

        if activation == "relu":
            self.activation = nn.ReLU()
        else:
            self.activation = nn.Sigmoid()

        self.fc2 = nn.Linear(128, 6)

    def forward(self, x):

        x = torch.flatten(x, start_dim=1)

        x = self.fc1(x)

        x = self.activation(x)

        x = self.fc2(x)

        return x


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_model(activation):

    model = SimpleTwoLayerNN(
        activation=activation
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    losses = []

    print()
    print("=" * 70)
    print(f"TRAINING WITH {activation.upper()}")
    print("=" * 70)

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(loader)

        losses.append(epoch_loss)

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Loss: {epoch_loss:.4f}"
        )

    return losses


# ============================================================
# MAIN EXPERIMENT
# ============================================================

print("=" * 70)
print("PART 0.2 — RELU VS SIGMOID ACTIVATION COMPARISON")
print("=" * 70)

print(f"Device: {DEVICE}")
print(f"Training images: {len(dataset)}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")


relu_losses = train_model("relu")

sigmoid_losses = train_model("sigmoid")


# ============================================================
# FINAL RESULTS
# ============================================================

print()
print("=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(f"ReLU final loss:    {relu_losses[-1]:.4f}")
print(f"Sigmoid final loss: {sigmoid_losses[-1]:.4f}")


# ============================================================
# PLOT
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, EPOCHS + 1),
    relu_losses,
    label="ReLU"
)

plt.plot(
    range(1, EPOCHS + 1),
    sigmoid_losses,
    label="Sigmoid"
)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")

plt.title("ReLU vs Sigmoid Convergence")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    r"results\figures\part0_2_relu_vs_sigmoid.png",
    dpi=300
)

plt.show()

print()
print("Plot saved to:")
print(r"results\figures\part0_2_relu_vs_sigmoid.png")

print()
print("=" * 70)
print("PART 0.2 COMPLETED")
print("=" * 70)