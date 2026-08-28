import torch
import torch.nn as nn


# ============================================================
# PART 0.1 — SIMPLE 2-LAYER NEURAL NETWORK
# ============================================================


class SimpleTwoLayerNN(nn.Module):
    """
    A simple fully connected neural network with:

    Input → Linear → ReLU → Linear → Output

    The network is intentionally implemented explicitly
    without using nn.Sequential.
    """

    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()

        # First trainable layer
        self.fc1 = nn.Linear(input_size, hidden_size)

        # Non-linear activation
        self.relu = nn.ReLU()

        # Second trainable layer
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):

        # Flatten the image while preserving the batch dimension.
        # [batch_size, 3, 200, 200]
        # becomes
        # [batch_size, 120000]
        x = x.view(x.size(0), -1)

        # First linear transformation
        x = self.fc1(x)

        # Non-linear activation
        x = self.relu(x)

        # Final linear transformation
        x = self.fc2(x)

        return x


# ============================================================
# MODEL CONFIGURATION
# ============================================================

INPUT_SIZE = 3 * 200 * 200
HIDDEN_SIZE = 128
NUM_CLASSES = 6


# ============================================================
# CREATE MODEL
# ============================================================

model = SimpleTwoLayerNN(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_classes=NUM_CLASSES
)


# ============================================================
# MODEL INFORMATION
# ============================================================

print("=" * 70)
print("PART 0.1 — SIMPLE 2-LAYER NEURAL NETWORK")
print("=" * 70)

print("\nModel architecture:")
print(model)

print(f"\nInput size: {INPUT_SIZE}")
print(f"Hidden size: {HIDDEN_SIZE}")
print(f"Number of classes: {NUM_CLASSES}")


# ============================================================
# PARAMETER COUNT
# ============================================================

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nParameter information:")
print(f"Total parameters: {total_parameters:,}")
print(f"Trainable parameters: {trainable_parameters:,}")


# ============================================================
# FORWARD-PASS TEST
# ============================================================

# Create a dummy batch of 32 RGB images.
dummy_input = torch.randn(
    32,
    3,
    200,
    200
)

output = model(dummy_input)

print("\nForward-pass test:")
print(f"Input shape:  {dummy_input.shape}")
print(f"Output shape: {output.shape}")


# ============================================================
# EXPECTED OUTPUT
# ============================================================

print("\nExpected output shape:")
print("torch.Size([32, 6])")

print("\n" + "=" * 70)
print("PART 0.1 FORWARD PASS COMPLETED")
print("=" * 70)