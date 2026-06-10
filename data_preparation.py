"""Load images and split dataset into train, validation, and test sets."""

import os
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from utils import CLASS_LABELS, project_root


IMAGE_SIZE = (128, 128)
RANDOM_SEED = 42


def _collect_image_paths(data_dir: Path) -> tuple[list[str], list[int]]:
    """Collect image paths and labels from RG/NRG folders."""
    paths, labels = [], []
    for class_name, label in CLASS_LABELS.items():
        class_dir = data_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Class folder not found: {class_dir}")
        for fname in sorted(os.listdir(class_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(str(class_dir / fname))
                labels.append(label)
    return paths, labels


def split_dataset(
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict:
    """
    Split the provided dataset into training, validation, and testing sets.
    Returns paths and labels for each split.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    data_dir = project_root() / "data" / "train"
    paths, labels = _collect_image_paths(data_dir)

    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        paths,
        labels,
        test_size=test_ratio,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    val_size = val_ratio / (train_ratio + val_ratio)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=val_size,
        random_state=RANDOM_SEED,
        stratify=train_val_labels,
    )

    splits = {
        "train": {"paths": train_paths, "labels": train_labels},
        "val": {"paths": val_paths, "labels": val_labels},
        "test": {"paths": test_paths, "labels": test_labels},
    }

    print("\nDataset Split Summary")
    print("-" * 40)
    for name, split in splits.items():
        n_glaucoma = sum(split["labels"])
        n_normal = len(split["labels"]) - n_glaucoma
        print(f"{name.capitalize():12} : {len(split['labels'])} images "
              f"(NRG: {n_normal}, RG: {n_glaucoma})")

    return splits


def load_images(paths: list[str], target_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Load and preprocess images into a numpy array (N, H, W, C), values in [0, 1]."""
    images = []
    for path in paths:
        img = Image.open(path).convert("RGB").resize(target_size, Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        images.append(arr)
    return np.array(images, dtype=np.float32)


def prepare_ml_features(splits: dict) -> dict:
    """Load flattened image features for traditional ML models."""
    result = {}
    for name in ("train", "val", "test"):
        X = load_images(splits[name]["paths"])
        X_flat = X.reshape(len(X), -1)
        y = np.array(splits[name]["labels"])
        result[name] = {"X": X_flat, "y": y}
    return result
