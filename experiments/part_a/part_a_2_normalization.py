import os
import torch
from torchvision import datasets, transforms

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TRAIN_DIR = os.path.join(ROOT, "data", "raw", "NEU-DET", "train", "images")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)

image, label = dataset[0]

print("=" * 70)
print("PART A.2 — IMAGE NORMALIZATION")
print("=" * 70)

print("Normalization:")
print("Mean = [0.5, 0.5, 0.5]")
print("Std  = [0.5, 0.5, 0.5]")

print("\nSample tensor:")
print(f"Shape: {image.shape}")
print(f"Minimum value: {image.min().item():.4f}")
print(f"Maximum value: {image.max().item():.4f}")
print(f"Mean value: {image.mean().item():.4f}")
print(f"Standard deviation: {image.std().item():.4f}")

print("\nWhy normalization?")
print("It puts pixel values on a more consistent scale,")
print("which helps CNN training converge more efficiently.")

print("\n" + "=" * 70)
print("PART A.2 COMPLETED")
print("=" * 70)