from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "NEU-DET" / "train" / "images"
VALIDATION_DIR = (
    PROJECT_ROOT / "data" / "raw" / "NEU-DET" / "validation" / "images"
)


# ============================================================
# 2. BASIC PATH VERIFICATION
# ============================================================

print("=" * 70)
print("NEU SURFACE DEFECT DATASET AUDIT")
print("=" * 70)

print(f"\nProject root:")
print(PROJECT_ROOT)

print(f"\nTraining directory:")
print(TRAIN_DIR)

print(f"\nValidation directory:")
print(VALIDATION_DIR)

print("\nPath verification:")

if TRAIN_DIR.exists():
    print("✓ Training directory exists")
else:
    raise FileNotFoundError(
        f"Training directory not found: {TRAIN_DIR}"
    )

if VALIDATION_DIR.exists():
    print("✓ Validation directory exists")
else:
    raise FileNotFoundError(
        f"Validation directory not found: {VALIDATION_DIR}"
    )


# ============================================================
# 3. IMAGE TRANSFORM
# ============================================================
#
# ImageFolder returns PIL images by default.
# To inspect tensor dimensions, we convert images to tensors.
#
# We deliberately do NOT normalize here.
# This is an audit, not the final training pipeline.
# ============================================================

transform = transforms.ToTensor()


# ============================================================
# 4. LOAD DATASETS USING ImageFolder
# ============================================================

train_dataset = datasets.ImageFolder(
    root=TRAIN_DIR,
    transform=transform
)

validation_dataset = datasets.ImageFolder(
    root=VALIDATION_DIR,
    transform=transform
)


# ============================================================
# 5. DATASET SIZE
# ============================================================

print("\n" + "=" * 70)
print("DATASET SIZE")
print("=" * 70)

print(f"\nTraining images:   {len(train_dataset)}")
print(f"Validation images: {len(validation_dataset)}")
print(f"Total images:      {len(train_dataset) + len(validation_dataset)}")


# ============================================================
# 6. CLASS INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("CLASS INFORMATION")
print("=" * 70)

print(f"\nNumber of classes: {len(train_dataset.classes)}")

print("\nClass names:")

for index, class_name in enumerate(train_dataset.classes):
    print(f"  {index}: {class_name}")

print("\nImageFolder class_to_idx mapping:")

for class_name, class_index in train_dataset.class_to_idx.items():
    print(f"  {class_name} -> {class_index}")


# ============================================================
# 7. VERIFY VALIDATION CLASS MAPPING
# ============================================================

print("\nValidation class_to_idx mapping:")

for class_name, class_index in validation_dataset.class_to_idx.items():
    print(f"  {class_name} -> {class_index}")

if train_dataset.class_to_idx == validation_dataset.class_to_idx:
    print("\n✓ Training and validation class mappings are identical")
else:
    raise ValueError(
        "\nTraining and validation class mappings do not match!"
    )


# ============================================================
# 8. IMAGES PER CLASS
# ============================================================

print("\n" + "=" * 70)
print("IMAGES PER CLASS")
print("=" * 70)


def count_classes(dataset):
    counter = Counter(label for _, label in dataset.samples)

    for class_index, class_name in enumerate(dataset.classes):
        print(
            f"  {class_name:20s}: "
            f"{counter[class_index]} images"
        )

    return counter


print("\nTraining set:")
train_counts = count_classes(train_dataset)

print("\nValidation set:")
validation_counts = count_classes(validation_dataset)


# ============================================================
# 9. VERIFY DATASET BALANCE
# ============================================================

print("\n" + "=" * 70)
print("DATASET BALANCE")
print("=" * 70)

train_values = list(train_counts.values())
validation_values = list(validation_counts.values())

if len(set(train_values)) == 1:
    print("✓ Training dataset is perfectly balanced")
else:
    print("⚠ Training dataset is not perfectly balanced")

if len(set(validation_values)) == 1:
    print("✓ Validation dataset is perfectly balanced")
else:
    print("⚠ Validation dataset is not perfectly balanced")


# ============================================================
# 10. INSPECT IMAGE DIMENSIONS
# ============================================================

print("\n" + "=" * 70)
print("IMAGE DIMENSIONS")
print("=" * 70)

dimensions = Counter()
modes = Counter()
channels = Counter()


def inspect_images(dataset):
    for image_path, _ in dataset.samples:
        with Image.open(image_path) as image:

            dimensions[image.size] += 1
            modes[image.mode] += 1

            if image.mode == "L":
                channels["1-channel grayscale"] += 1
            elif image.mode == "RGB":
                channels["3-channel RGB"] += 1
            elif image.mode == "RGBA":
                channels["4-channel RGBA"] += 1
            else:
                channels[f"Other ({image.mode})"] += 1


print("\nInspecting training images...")
inspect_images(train_dataset)

print("\nUnique image dimensions:")
for dimension, count in dimensions.items():
    print(f"  {dimension}: {count} images")

print("\nImage modes:")
for mode, count in modes.items():
    print(f"  {mode}: {count} images")

print("\nChannel information:")
for channel_type, count in channels.items():
    print(f"  {channel_type}: {count} images")


# ============================================================
# 11. INSPECT A SAMPLE TENSOR
# ============================================================

print("\n" + "=" * 70)
print("SAMPLE TENSOR")
print("=" * 70)

sample_image, sample_label = train_dataset[0]

print(f"\nTensor shape: {sample_image.shape}")
print(f"Tensor dtype: {sample_image.dtype}")
print(f"Minimum pixel value: {sample_image.min().item():.4f}")
print(f"Maximum pixel value: {sample_image.max().item():.4f}")
print(f"Sample label index: {sample_label}")
print(f"Sample label name: {train_dataset.classes[sample_label]}")


# ============================================================
# 12. DATALOADER TEST
# ============================================================

print("\n" + "=" * 70)
print("DATALOADER TEST")
print("=" * 70)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

images, labels = next(iter(train_loader))

print(f"\nBatch image shape: {images.shape}")
print(f"Batch label shape: {labels.shape}")
print(f"Batch image dtype: {images.dtype}")
print(f"Batch label dtype: {labels.dtype}")


# ============================================================
# 13. GPU ENVIRONMENT
# ============================================================

print("\n" + "=" * 70)
print("PYTORCH / GPU ENVIRONMENT")
print("=" * 70)

print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():

    print(f"GPU count: {torch.cuda.device_count()}")

    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    print(
        f"CUDA version used by PyTorch: "
        f"{torch.version.cuda}"
    )

else:
    print("⚠ CUDA is not available. Training will use CPU.")


# ============================================================
# 14. FINAL AUDIT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("AUDIT SUMMARY")
print("=" * 70)

print(f"""
Training images:       {len(train_dataset)}
Validation images:     {len(validation_dataset)}
Total images:          {len(train_dataset) + len(validation_dataset)}

Number of classes:     {len(train_dataset.classes)}

Classes:
{train_dataset.classes}

Training batch size:   32
Sample tensor shape:   {sample_image.shape}
Batch tensor shape:     {images.shape}
""")

print("=" * 70)
print("DATASET AUDIT COMPLETED SUCCESSFULLY")
print("=" * 70)