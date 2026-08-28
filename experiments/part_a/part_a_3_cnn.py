import torch
import torch.nn as nn


class DefectCNN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.flatten = nn.Flatten()

        self.fc = nn.Linear(64 * 50 * 50, num_classes)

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


print("=" * 70)
print("PART A.3 — CNN CLASSIFIER")
print("=" * 70)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DefectCNN(num_classes=6).to(device)

print("Device:", device)
print("\nModel architecture:")
print(model)

x = torch.randn(32, 3, 200, 200).to(device)

with torch.no_grad():
    output = model(x)

print("\nInput shape:", x.shape)
print("Output shape:", output.shape)
print("Expected output shape: torch.Size([32, 6])")

print("\n✓ CNN forward pass successful")
print("=" * 70)