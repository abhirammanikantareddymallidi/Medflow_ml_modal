"""
debug_predict.py
================
Full diagnostic debug tool for MobileNetV3 Medical Waste Classification.

Usage:
    python debug_predict.py "path/to/image.jpg"
"""

import json
import os
import pathlib
import sys
import numpy as np
from PIL import Image

# Ensure UTF-8 on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = pathlib.Path(__file__).parent.resolve()
TORCH_MODEL_PATH = BASE_DIR / "models" / "medical_waste_mobilenetv3.pt"
KERAS_MODEL_PATH = BASE_DIR / "models" / "medical_waste_mobilenetv3.keras"
CLASSES_JSON = BASE_DIR / "models" / "classes.json"
CLASSES_TXT = BASE_DIR / "classes.txt"
METADATA_JSON = BASE_DIR / "models" / "model_metadata.json"

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.60

BIN_ANSI = {"YELLOW": "\033[93m", "RED": "\033[91m", "WHITE": "\033[97m",
             "BLUE": "\033[94m"}
RESET = "\033[0m"
BOLD = "\033[1m"


def load_class_names() -> list:
    """Load class names: classes.json > checkpoint > classes.txt."""
    if CLASSES_JSON.exists():
        with open(CLASSES_JSON, "r", encoding="utf-8") as f:
            d = json.load(f)
        return [d[str(i)] for i in range(len(d))]
    if TORCH_MODEL_PATH.exists():
        try:
            import torch
            ckpt = torch.load(str(TORCH_MODEL_PATH), map_location="cpu")
            if isinstance(ckpt, dict) and "class_names" in ckpt:
                return ckpt["class_names"]
        except Exception:
            pass
    if CLASSES_TXT.exists():
        with open(CLASSES_TXT, "r", encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]
    return []


def run_debug_prediction(image_path: str):
    import waste_mapping

    img_p = pathlib.Path(image_path)
    if not img_p.exists():
        print(f"[ERROR] Image not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    try:
        raw_pil = Image.open(str(img_p))
        orig_shape = f"{raw_pil.width}x{raw_pil.height} mode={raw_pil.mode}"
        img_rgb = raw_pil.convert("RGB")
    except Exception as e:
        print(f"[ERROR] Cannot open image: {e}", file=sys.stderr)
        sys.exit(1)

    file_classes = load_class_names()

    model_name = "N/A"
    input_shape_str = "N/A"
    output_shape_str = "N/A"
    num_model_classes = 0
    class_mapping = []
    probabilities = None

    # ── Try PyTorch ──
    if TORCH_MODEL_PATH.exists():
        try:
            import torch
            from torch import nn
            from torchvision import models, transforms

            ckpt = torch.load(str(TORCH_MODEL_PATH), map_location="cpu")
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            hidden_dim = state["classifier.0.weight"].shape[0] if "classifier.0.weight" in state else 512
            class_mapping = (ckpt.get("class_names", file_classes)
                             if isinstance(ckpt, dict) and "class_names" in ckpt
                             else file_classes)
            if "classifier.3.weight" in state:
                num_cls = state["classifier.3.weight"].shape[0]
            elif isinstance(ckpt, dict):
                num_cls = ckpt.get("num_classes", len(class_mapping))
            else:
                num_cls = len(class_mapping)

            model = models.mobilenet_v3_large(weights=None)
            in_f = model.classifier[0].in_features
            model.classifier = nn.Sequential(
                nn.Linear(in_f, hidden_dim), nn.Hardswish(), nn.Dropout(0.3),
                nn.Linear(hidden_dim, num_cls)
            )
            model.load_state_dict(state)
            model.eval()

            tfm = transforms.Compose([
                transforms.Resize(IMG_SIZE),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            tensor = tfm(img_rgb).unsqueeze(0)

            with torch.no_grad():
                logits = model(tensor)
                probabilities = torch.softmax(logits, dim=1).squeeze(0).numpy()

            model_name = f"medical_waste_mobilenetv3.pt (PyTorch MobileNetV3-Large, {num_cls} classes)"
            input_shape_str = str(tuple(tensor.shape))
            output_shape_str = str(tuple(logits.shape))
            num_model_classes = num_cls
        except Exception as e:
            print(f"[DEBUG] PyTorch failed: {e}", file=sys.stderr)

    # ── Try Keras fallback ──
    if probabilities is None and KERAS_MODEL_PATH.exists():
        try:
            import tensorflow as tf
            from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
            model = tf.keras.models.load_model(str(KERAS_MODEL_PATH))
            arr = np.array(img_rgb.resize(IMG_SIZE), dtype=np.float32)
            arr_in = preprocess_input(np.expand_dims(arr, 0))
            raw_p = model.predict(arr_in, verbose=0)
            probabilities = raw_p[0]
            model_name = "medical_waste_mobilenetv3.keras (TF/Keras)"
            input_shape_str = str(arr_in.shape)
            output_shape_str = str(raw_p.shape)
            num_model_classes = raw_p.shape[-1]
            if not class_mapping:
                class_mapping = file_classes
        except Exception as e:
            print(f"[DEBUG] Keras failed: {e}", file=sys.stderr)

    if probabilities is None:
        print("[ERROR] Could not run inference. Make sure a trained model exists.", file=sys.stderr)
        sys.exit(1)

    # Ensure class_mapping matches probabilities length
    if len(class_mapping) != len(probabilities):
        print(f"[WARN] class_mapping ({len(class_mapping)}) != probs ({len(probabilities)}). Using file classes.")
        class_mapping = file_classes
    if len(class_mapping) != len(probabilities):
        class_mapping = [f"class_{i}" for i in range(len(probabilities))]

    pred_idx = int(np.argmax(probabilities))
    confidence = float(probabilities[pred_idx])
    pred_class = class_mapping[pred_idx]

    info = waste_mapping.get_waste_info(pred_class)
    if info is not None:
        label = info["label"]
        category = info["category"]
        bin_colour = info["bin"]
    else:
        label = pred_class.replace("_", " ").title()
        category = "Non-Biomedical / Unrecognized Waste"
        bin_colour = "Non-Biomedical / Unrecognized Waste"

    top5_idx = np.argsort(probabilities)[::-1][:5]

    print("\n========================================")
    print("PREDICTION DEBUG")
    print("========================================")
    print(f"Image shape: ({raw_pil.width}, {raw_pil.height}, 3)")
    print("Image preprocessing: Resize(224, 224) -> ToTensor() -> Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])")
    print(f"Predicted index: {pred_idx}")
    print(f"Predicted class: {pred_class}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print()
    print("Top 5 predictions:")
    for rank, idx in enumerate(top5_idx, 1):
        cn = class_mapping[idx] if idx < len(class_mapping) else f"class_{idx}"
        ci = waste_mapping.get_waste_info(cn)
        lbl = ci["label"] if ci else cn.replace("_", " ").title()
        print(f"{rank}. {lbl} ({cn}): {probabilities[idx]*100:.2f}%")
    print()
    print(f"Mapped category: {category}")
    print(f"Mapped bin: {bin_colour}")
    print("========================================")

    # Detailed debug print
    print(f"Number of classes: {len(class_mapping)}")
    for i, cn in enumerate(class_mapping):
        print(f"  {i:>2} -> {cn}")
    print(f"Predicted index: {pred_idx}")
    print(f"Predicted class: {pred_class}")
    print(f"Confidence: {confidence:.6f}")
    print("\nTop 10 predictions:")
    top10_idx = np.argsort(probabilities)[::-1][:10]
    for rank, i in enumerate(top10_idx, 1):
        cn_i = class_mapping[i] if i < len(class_mapping) else f"class_{i}"
        print(f"  {rank:>2}. {cn_i:<35}: {probabilities[i]*100:6.2f}%")
    print("========================================\n")


def main():
    if len(sys.argv) < 2:
        print("Usage: python debug_predict.py <path_to_image>")
        print('Example: python debug_predict.py "sample_images/used_gloves.jpg"')
        sys.exit(1)
    run_debug_prediction(sys.argv[1])


if __name__ == "__main__":
    main()
