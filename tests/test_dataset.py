"""
Unit tests for dataset loading and compatibility with TensorFlow.
"""

from pathlib import Path
import tensorflow as tf


def test_keras_image_dataset_from_directory():
    """Verify that sample dataset can be loaded cleanly via tf.keras.utils.image_dataset_from_directory."""
    dataset_dir = Path(__file__).resolve().parent.parent / "data" / "sample"
    assert dataset_dir.exists(), f"Sample dataset directory {dataset_dir} does not exist."

    # Load dataset batch
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory=str(dataset_dir),
        image_size=(256, 256),
        batch_size=16,
        label_mode="categorical"
    )

    class_names = dataset.class_names
    assert len(class_names) == 8, f"Expected 8 classes, found {len(class_names)}: {class_names}"

    # Verify a single batch shape
    for images, labels in dataset.take(1):
        assert images.shape == (16, 256, 256, 3), f"Unexpected image batch shape: {images.shape}"
        assert labels.shape == (16, 8), f"Unexpected label batch shape: {labels.shape}"
        break
