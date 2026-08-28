import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

TRAIN_DIR = os.path.join(
    PROJECT_ROOT, "data", "raw", "NEU-DET", "train", "images"
)

VAL_DIR = os.path.join(
    PROJECT_ROOT, "data", "raw", "NEU-DET", "validation", "images"
)


# Augmentation is applied ONLY to training images
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomCrop(180),
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])


# Validation data must remain unchanged
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])


train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


print("=" * 70)
print("PART B.7 — DATA AUGMENTATION")
print("=" * 70)

print(f"Training images: {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")
print(f"Classes: {train_dataset.classes}")

images, labels = next(iter(train_loader))

print("\nBatch shape:", images.shape)
print("Labels shape:", labels.shape)

print("\nTraining augmentations:")
print("RandomHorizontalFlip")
print("RandomRotation(15)")
print("RandomCrop(180)")
print("Resize(200, 200)")

print("\nValidation augmentation: NONE")

print("\nPART B.7 COMPLETED")