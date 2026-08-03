#!/usr/bin/env python3
"""
CLI launcher to populate data/sample dataset.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.download_dataset import setup_sample_dataset

if __name__ == "__main__":
    target_directory = Path(__file__).resolve().parent / "sample"
    setup_sample_dataset(target_dir=str(target_directory), num_classes=8, images_per_class=60)
