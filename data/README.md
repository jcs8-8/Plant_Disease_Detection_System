# 🍃 Plant Disease Detection Dataset Documentation

This directory contains data structures, dataset samples, and preprocessing artifacts for the deep learning plant disease detection pipeline.

---

## 📌 Dataset Source & Attribution

- **Primary Source**: [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
- **Original Research Citation**:
  > Hughes, D. P., & Salathé, M. (2015). *An open access repository of plant image datasets for plant disease detection*. arXiv preprint arXiv:1511.08060.
- **License**: **Creative Commons Attribution 4.0 International (CC BY 4.0)** / Open Access
- **Classes**: 38 original crop & disease classes covering Apple, Blueberry, Cherry, Corn, Grape, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato.

---

## 📂 Directory Structure & Usage

The dataset directory is organized into three tiers:

```
data/
├── raw/               # Full uncompressed original dataset images (Git-ignored)
├── processed/         # Resized, normalized, and split train/val/test datasets
└── sample/            # Small representative sample subset (~60 images/class)
    ├── Apple___Apple_scab/
    ├── Apple___Black_rot/
    ├── Apple___healthy/
    ├── Potato___Early_blight/
    ├── Potato___Late_blight/
    ├── Potato___healthy/
    ├── Tomato___Early_blight/
    └── Tomato___healthy/
```

### TensorFlow Integration
The subfolder layout under `data/sample/` and `data/processed/` follows TensorFlow standard directory conventions and is directly compatible with `tf.keras.utils.image_dataset_from_directory`:

```python
import tensorflow as tf

train_ds = tf.keras.utils.image_dataset_from_directory(
    'data/sample',
    image_size=(256, 256),
    batch_size=32,
    label_mode='categorical'
)
```

---

## 🔄 Re-generating Sample Data
To populate or regenerate the sample dataset at any time, run:
```bash
python data/download_sample_data.py
```
