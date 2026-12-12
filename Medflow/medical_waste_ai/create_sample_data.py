"""
create_sample_data.py
=====================
Helper script to populate sample test/validation images for each waste class
so that the pipeline (train.py, evaluate.py, predict.py, app.py) can be tested
immediately.
"""

import pathlib

import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = pathlib.Path(__file__).parent.resolve()
DATASET_DIR = BASE_DIR / "dataset"

CLASSES = [
    # YELLOW
    ("blood_soaked_cotton", (240, 240, 240), (180, 20, 20), "Cotton + Blood"),
    ("used_bandage", (245, 235, 220), (190, 40, 40), "Bandage Strip"),
    ("anatomical_waste", (200, 100, 100), (150, 20, 20), "Anatomical"),
    ("expired_medicine", (220, 240, 255), (100, 100, 200), "Expired Pills"),
    ("pharmaceutical_waste", (230, 220, 240), (120, 80, 150), "Pharma Waste"),
    ("contaminated_linen", (220, 230, 220), (180, 50, 50), "Soiled Linen"),
    # RED
    ("used_gloves", (100, 160, 240), (50, 100, 200), "Nitrile Glove"),
    ("iv_tube", (230, 240, 255), (80, 160, 220), "IV Tubing"),
    ("catheter", (240, 240, 200), (200, 180, 50), "Catheter Tube"),
    ("urine_bag", (245, 245, 220), (220, 190, 40), "Urine Drainage"),
    (
        "plastic_syringe_without_needle",
        (230, 240, 250),
        (100, 150, 200),
        "Syringe Body",
    ),
    ("plastic_medical_tubing", (220, 240, 240), (50, 180, 180), "Medical Tube"),
    # WHITE
    ("needle", (200, 200, 210), (120, 120, 130), "Steel Needle"),
    ("syringe_with_needle", (220, 230, 240), (150, 150, 160), "Syringe+Needle"),
    ("scalpel", (210, 215, 225), (100, 110, 130), "Surgical Scalpel"),
    ("blade", (200, 210, 220), (80, 90, 110), "Surgical Blade"),
    ("contaminated_sharp", (215, 215, 215), (160, 40, 40), "Sharp + Biohazard"),
    # BLUE
    ("medicine_vial", (210, 230, 250), (60, 120, 200), "Glass Vial"),
    ("ampoule", (220, 240, 245), (40, 140, 180), "Glass Ampoule"),
    ("broken_glass", (230, 240, 250), (100, 170, 220), "Broken Glass"),
    ("glass_bottle", (200, 230, 220), (50, 150, 100), "Glass Bottle"),
    ("metallic_implant", (190, 195, 205), (120, 125, 135), "Metal Implant"),
]


def make_sample_image(label_text, bg_color, fg_color, variation=0):
    img = Image.new("RGB", (224, 224), color=bg_color)
    draw = ImageDraw.Draw(img)

    # Add background pattern / noise variations
    np.random.seed(variation + hash(label_text) % 10000)
    for _ in range(8):
        x1, y1 = np.random.randint(10, 214, size=2)
        x2, y2 = x1 + np.random.randint(10, 80), y1 + np.random.randint(10, 80)
        draw.ellipse([x1, y1, x2, y2], fill=fg_color)

    # Draw main central medical item shape
    draw.rectangle([40, 60, 184, 164], outline=fg_color, width=4)
    draw.text((45, 95), label_text, fill=(20, 20, 20))
    draw.text((45, 120), f"Sample #{variation + 1}", fill=(40, 40, 40))

    return img


def main():
    print("Generating sample dataset images for quick-testing...")
    splits = [("train", 6), ("validation", 2), ("test", 2)]

    for split_name, count_per_class in splits:
        split_dir = DATASET_DIR / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        for class_name, bg_color, fg_color, label_text in CLASSES:
            class_dir = split_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            for i in range(count_per_class):
                img = make_sample_image(label_text, bg_color, fg_color, variation=i)
                img.save(class_dir / f"sample_{i + 1:02d}.jpg", quality=90)

    # Also save a few standalone test images for CLI prediction
    test_samples_dir = BASE_DIR / "sample_images"
    test_samples_dir.mkdir(exist_ok=True)
    sample_showcases = [
        ("used_gloves", (100, 160, 240), (50, 100, 200), "Nitrile Glove"),
        ("needle", (200, 200, 210), (120, 120, 130), "Steel Needle"),
        ("blood_soaked_cotton", (240, 240, 240), (180, 20, 20), "Blood Cotton"),
        ("medicine_vial", (210, 230, 250), (60, 120, 200), "Glass Vial"),
    ]
    for name, bg, fg, lbl in sample_showcases:
        img = make_sample_image(lbl, bg, fg, 99)
        img.save(test_samples_dir / f"{name}.jpg", quality=95)

    print(f"Sample images created in {DATASET_DIR} and {test_samples_dir}")


if __name__ == "__main__":
    main()
