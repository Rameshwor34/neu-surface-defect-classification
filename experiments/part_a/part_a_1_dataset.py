import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TRAIN_DIR = os.path.join(ROOT, "data", "raw", "NEU-DET", "train", "images")
VAL_DIR = os.path.join(ROOT, "data", "raw", "NEU-DET", "validation", "images")

transform = transforms.ToTensor()

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print("=" * 70)
print("PART A.1 — NEU DATASET LOADING")
print("=" * 70)

print(f"Training images: {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")
print(f"Total images: {len(train_dataset) + len(val_dataset)}")

print("\nClasses:")
for name, index in train_dataset.class_to_idx.items():
    print(f"  {index}: {name}")

print("\nImages per class:")
for class_name in train_dataset.classes:
    count = sum(
        1 for _, label in train_dataset.samples
        if label == train_dataset.class_to_idx[class_name]
    )
    print(f"  {class_name}: {count} training images")

print("\nImage dimensions:")

image, label = train_dataset[0]

print(f"Tensor shape: {image.shape}")
print(f"Image height: {image.shape[1]}")
print(f"Image width: {image.shape[2]}")
print(f"Channels: {image.shape[0]}")

print("\nDataLoader:")
images, labels = next(iter(train_loader))
print(f"Batch image shape: {images.shape}")
print(f"Batch label shape: {labels.shape}")

print("\n" + "=" * 70)
print("PART A.1 COMPLETED")
print("=" * 70)