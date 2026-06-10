#!/usr/bin/env python3
"""Download and extract the glaucoma dataset from Google Drive."""

import subprocess
import sys
import zipfile
from pathlib import Path

DATASET_ID = "1bnzDDyynsmxK-4zcef5wzudq8B00RX4O"
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
ZIP_PATH = PROJECT_DIR / "glaucoma_dataset.zip"


def main():
    print("Downloading glaucoma dataset...")
    try:
        import gdown
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])
        import gdown

    gdown.download(
        f"https://drive.google.com/uc?id={DATASET_ID}",
        str(ZIP_PATH),
        quiet=False,
    )

    print("Extracting dataset...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DATA_DIR)

    print(f"Dataset ready at: {DATA_DIR / 'train'}")
    ZIP_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
