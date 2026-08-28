import torch
import torch.nn as nn


print("=" * 70)
print("PART 0.3 — CROSS-ENTROPY LOSS VS MSE LOSS")
print("=" * 70)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

NUM_CLASSES = 6
BATCH_SIZE = 32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {device}")
print(f"Number of classes: {NUM_CLASSES}")
print(f"Batch size: {BATCH_SIZE}")


# ------------------------------------------------------------
# Create sample model outputs
# ------------------------------------------------------------

# Simulated neural-network outputs (logits)
logits = torch.tensor(
    [
        [3.0, 1.0, 0.5, 0.2, 0.1, 0.0],
        [0.2, 2.8, 0.5, 0.1, 0.0, 0.3],
        [0.1, 0.2, 3.5, 0.4, 0.3, 0.0],
        [0.2, 0.1, 0.3, 3.2, 0.5, 0.2],
    ],
    dtype=torch.float32,
).to(device)

# Correct class indices
targets = torch.tensor(
    [0, 1, 2, 3],
    dtype=torch.long,
).to(device)


# ------------------------------------------------------------
# Cross-Entropy Loss
# ------------------------------------------------------------

cross_entropy = nn.CrossEntropyLoss()

ce_loss = cross_entropy(logits, targets)


# ------------------------------------------------------------
# MSE Loss
# ------------------------------------------------------------

# Convert class indices to one-hot target vectors
targets_one_hot = torch.zeros(
    targets.size(0),
    NUM_CLASSES,
    device=device,
)

targets_one_hot.scatter_(
    1,
    targets.unsqueeze(1),
    1.0,
)

# Convert logits to probabilities for a fair MSE comparison
probabilities = torch.softmax(logits, dim=1)

mse = nn.MSELoss()

mse_loss = mse(probabilities, targets_one_hot)


# ------------------------------------------------------------
# Display results
# ------------------------------------------------------------

print()
print("=" * 70)
print("MODEL OUTPUT")
print("=" * 70)

print("Logits:")
print(logits)

print()
print("Predicted probabilities:")
print(probabilities)

print()
print("Target class indices:")
print(targets)

print()
print("One-hot targets:")
print(targets_one_hot)


print()
print("=" * 70)
print("LOSS COMPARISON")
print("=" * 70)

print(f"Cross-Entropy Loss: {ce_loss.item():.6f}")
print(f"MSE Loss:           {mse_loss.item():.6f}")


print()
print("=" * 70)
print("INTERPRETATION")
print("=" * 70)

print("CrossEntropyLoss is preferred for multi-class classification.")
print("It works directly with class indices and is designed for")
print("classification through the combination of log-softmax and")
print("negative log-likelihood loss.")

print()
print("MSELoss measures squared numerical differences between")
print("predicted values and target values. It is mainly designed")
print("for regression and is less suitable for multi-class")
print("classification.")

print()
print("=" * 70)
print("PART 0.3 COMPLETED")
print("=" * 70)