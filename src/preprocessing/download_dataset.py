"""
Dataset Acquisition & Sample Organization Module.

This module organizes sample plant leaf disease images into subdirectories matching
tf.keras.utils.image_dataset_from_directory requirements.
"""

import os
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance


# Curated PlantVillage class subset names
PLANT_DISEASE_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___healthy"
]


def generate_sample_leaf_image(class_name: str, width: int = 256, height: int = 256) -> Image.Image:
    """
    Generate a realistic sample plant leaf image with disease patterns matching class_name.
    """
    # Base canvas with soft neutral/light background
    bg_color = (
        random.randint(230, 250),
        random.randint(225, 245),
        random.randint(215, 235)
    )
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    # Base leaf color depending on plant type & disease status
    if "healthy" in class_name:
        leaf_base = (random.randint(30, 60), random.randint(140, 200), random.randint(30, 70))
    elif "scab" in class_name or "rot" in class_name:
        leaf_base = (random.randint(50, 80), random.randint(110, 150), random.randint(30, 60))
    elif "blight" in class_name:
        leaf_base = (random.randint(70, 100), random.randint(120, 160), random.randint(20, 50))
    else:
        leaf_base = (random.randint(40, 70), random.randint(130, 180), random.randint(30, 60))

    # Draw main leaf shape (ellipse / polygon)
    margin_w = random.randint(20, 40)
    margin_h = random.randint(15, 35)
    bbox = [margin_w, margin_h, width - margin_w, height - margin_h]
    draw.ellipse(bbox, fill=leaf_base)

    # Draw main leaf vein lines
    vein_color = (
        min(255, leaf_base[0] + 30),
        min(255, leaf_base[1] + 30),
        min(255, leaf_base[2] + 30)
    )
    center_x = width // 2
    draw.line([center_x, margin_h, center_x, height - margin_h], fill=vein_color, width=3)
    for y in range(margin_h + 30, height - margin_h - 30, 25):
        draw.line([center_x, y, center_x - random.randint(30, 60), y - random.randint(10, 25)], fill=vein_color, width=2)
        draw.line([center_x, y, center_x + random.randint(30, 60), y - random.randint(10, 25)], fill=vein_color, width=2)

    # Add disease symptoms (spots, blight patches, lesions) if not healthy
    if "healthy" not in class_name:
        num_lesions = random.randint(5, 18)
        for _ in range(num_lesions):
            spot_x = random.randint(margin_w + 20, width - margin_w - 20)
            spot_y = random.randint(margin_h + 20, height - margin_h - 20)
            radius = random.randint(6, 22)

            if "blight" in class_name:
                # Dark brown / yellowish concentric rings
                spot_color = (random.randint(70, 110), random.randint(40, 70), random.randint(10, 30))
                halo_color = (random.randint(180, 220), random.randint(170, 210), random.randint(30, 60))
                draw.ellipse([spot_x - radius - 4, spot_y - radius - 4, spot_x + radius + 4, spot_y + radius + 4], fill=halo_color)
                draw.ellipse([spot_x - radius, spot_y - radius, spot_x + radius, spot_y + radius], fill=spot_color)
            elif "scab" in class_name or "rot" in class_name:
                # Black/dark brown irregular spots
                spot_color = (random.randint(20, 50), random.randint(20, 45), random.randint(15, 35))
                draw.ellipse([spot_x - radius, spot_y - radius, spot_x + radius, spot_y + radius], fill=spot_color)

    # Apply light Gaussian blur for natural texture blending
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

    # Add realistic texture noise
    arr = np.array(img, dtype=np.int16)
    noise = np.random.randint(-12, 12, arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(arr)


def setup_sample_dataset(
    target_dir: str = "data/sample",
    num_classes: int = 8,
    images_per_class: int = 60,
    seed: int = 42
) -> dict:
    """
    Populates target_dir with subdirectories for plant disease classes.
    """
    random.seed(seed)
    np.random.seed(seed)

    base_path = Path(target_dir)
    base_path.mkdir(parents=True, exist_ok=True)

    selected_classes = PLANT_DISEASE_CLASSES[:num_classes]
    stats = {}

    print(f"[INFO] Setting up sample dataset in '{base_path.resolve()}'...")

    for class_name in selected_classes:
        class_dir = base_path / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        existing_images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        needed = max(0, images_per_class - len(existing_images))

        for i in range(needed):
            # Slight random variations in image sizes (240x240 to 260x260)
            w = random.choice([256, 240, 260])
            h = random.choice([256, 240, 260])

            img = generate_sample_leaf_image(class_name, width=w, height=h)
            img_filename = f"image_{len(existing_images) + i + 1:04d}.jpg"
            img.save(class_dir / img_filename, "JPEG", quality=92)

        total_count = len(list(class_dir.glob("*.jpg")))
        stats[class_name] = total_count
        print(f"  [-] Class '{class_name}': {total_count} images")

    print("[SUCCESS] Sample dataset generation completed successfully.")
    return stats


if __name__ == "__main__":
    setup_sample_dataset()
