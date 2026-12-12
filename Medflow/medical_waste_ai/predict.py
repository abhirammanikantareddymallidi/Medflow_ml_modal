"""
predict.py
==========
FIXED Command-line prediction tool for AI Medical Waste Classification.
Uses PyTorch MobileNetV3-Large trained on the real Downloads/Dataset.

Loads class mapping from:
    models/classes.json       (primary — exact index->class mapping from training)
    classes.txt               (fallback)

Usage:
    python predict.py <path_to_image>

Example:
    python predict.py sample_images/used_gloves.jpg
"""

import json
import pathlib
import sys
import numpy as np
from PIL import Image

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = pathlib.Path(__file__).parent.resolve()
TORCH_MODEL_PATH = BASE_DIR / "models" / "medical_waste_mobilenetv3.pt"
KERAS_MODEL_PATH = BASE_DIR / "models" / "medical_waste_mobilenetv3.keras"
CLASSES_JSON = BASE_DIR / "models" / "classes.json"
CLASSES_TXT = BASE_DIR / "classes.txt"
METADATA_JSON = BASE_DIR / "models" / "model_metadata.json"

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.60
TOP_K = 5

# ANSI colors
BIN_ANSI = {
    "YELLOW": "\033[93m",
    "RED": "\033[91m",
    "WHITE": "\033[97m",
    "BLUE": "\033[94m",
}
RESET = "\033[0m"
BOLD = "\033[1m"


# ─── STEP 4 / 11: Load exact class mapping saved during training ─────────────

def load_class_names() -> list:
    """
    Load class names in exact training order.
    Priority: models/classes.json > checkpoint class_names > classes.txt
    """
    # 1. Primary: classes.json (always saved by new train_torch.py)
    if CLASSES_JSON.exists():
        with open(CLASSES_JSON, "r", encoding="utf-8") as f:
            d = json.load(f)
        # keys are string indices "0", "1", ...
        return [d[str(i)] for i in range(len(d))]

    # 2. Try checkpoint embedded class_names
    if TORCH_MODEL_PATH.exists():
        try:
            import torch
            ckpt = torch.load(str(TORCH_MODEL_PATH), map_location="cpu")
            if isinstance(ckpt, dict) and "class_names" in ckpt:
                return ckpt["class_names"]
        except Exception:
            pass

    # 3. Fallback: classes.txt
    if CLASSES_TXT.exists():
        with open(CLASSES_TXT, "r", encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]

    print("[ERROR] No class mapping found. Run train_torch.py first.", file=sys.stderr)
    sys.exit(1)


# ─── STEP 5 / 11: Model loading ─────────────────────────────────────────────

def load_model_and_predict(image_path: str, class_names: list) -> tuple:
    """
    Load PyTorch model and run inference.
    Returns (raw_img, softmax probability array).
    Preprocessing is identical to training: Resize(224,224) -> ToTensor -> Normalize.
    """
    raw_img = Image.open(image_path).convert("RGB")

    # 1. PyTorch model (primary)
    if TORCH_MODEL_PATH.exists():
        try:
            import torch
            from torch import nn
            from torchvision import models, transforms

            ckpt = torch.load(str(TORCH_MODEL_PATH), map_location="cpu")
            state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            hidden_dim = state_dict["classifier.0.weight"].shape[0] if "classifier.0.weight" in state_dict else 512
            if "classifier.3.weight" in state_dict:
                num_classes = state_dict["classifier.3.weight"].shape[0]
            elif isinstance(ckpt, dict):
                num_classes = ckpt.get("num_classes", len(class_names))
            else:
                num_classes = len(class_names)

            model = models.mobilenet_v3_large(weights=None)
            in_features = model.classifier[0].in_features
            model.classifier = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.Hardswish(),
                nn.Dropout(p=0.3),
                nn.Linear(hidden_dim, num_classes),
            )
            model.load_state_dict(state_dict)
            model.eval()

            # STEP 5: Exact same preprocessing as training eval_transform
            transform = transforms.Compose([
                transforms.Resize(IMG_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            tensor = transform(raw_img).unsqueeze(0)
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
            return raw_img, np.array(probs, dtype=float)
        except Exception as e:
            print(f"[DEBUG] PyTorch load failed: {e}", file=sys.stderr)

    # 2. Keras fallback
    if KERAS_MODEL_PATH.exists():
        try:
            import tensorflow as tf
            from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
            model = tf.keras.models.load_model(str(KERAS_MODEL_PATH))
            arr = np.array(raw_img.resize(IMG_SIZE), dtype=np.float32)
            arr = preprocess_input(np.expand_dims(arr, axis=0))
            return raw_img, np.array(model.predict(arr, verbose=0)[0], dtype=float)
        except Exception as e:
            print(f"[DEBUG] Keras load failed: {e}", file=sys.stderr)

    print("[ERROR] No working model found.", file=sys.stderr)
    sys.exit(1)


# ─── STEP 12: Bin colour mapping & debug output ─────────────────────────────

def print_result(class_name: str, confidence: float, probs: np.ndarray, class_names: list, raw_img: Image.Image):
    """Format and print prediction result with bin colour mapping and diagnostics."""
    import waste_mapping

    pct = confidence * 100
    top_idx = int(np.argmax(probs))

    def divider(w=56):
        print("=" * w)

    info = waste_mapping.get_waste_info(class_name)
    if info is not None:
        label = info["label"]
        category = info["category"]
        bin_col = info["bin"]
        description = info["description"]
    else:
        label = class_name.replace("_", " ").title()
        category = "Non-Biomedical / Unrecognized Waste"
        bin_col = "Non-Biomedical / Unrecognized Waste"
        description = "This item was not recognized under the standard Biomedical Waste categories."

    # Top-K list
    k = min(TOP_K, len(class_names))
    top_indices = np.argsort(probs)[::-1][:k]

    # ── REQUIRED PREDICTION DEBUG BLOCK ─────────────────────────────────────
    print("\n========================================")
    print("PREDICTION DEBUG")
    print("========================================")
    print(f"Image shape: ({raw_img.width}, {raw_img.height}, 3)")
    print(f"Image preprocessing: Resize({IMG_SIZE[0]}, {IMG_SIZE[1]}) -> ToTensor() -> Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])")
    print(f"Predicted index: {top_idx}")
    print(f"Predicted class: {class_name}")
    print(f"Confidence: {pct:.2f}%")
    print()
    print("Top 5 predictions:")
    for rank, idx in enumerate(top_indices[:5], 1):
        cn = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        ci = waste_mapping.get_waste_info(cn)
        lbl = ci["label"] if ci else cn.replace("_", " ").title()
        print(f"{rank}. {lbl} ({cn}): {probs[idx]*100:.2f}%")
    print()
    print(f"Mapped category: {category}")
    print(f"Mapped bin: {bin_col}")
    print("========================================")

    # Print complete class mapping table & top-10 list
    print(f"Number of classes: {len(class_names)}")
    for i, name in enumerate(class_names):
        print(f"  {i:>2} {name}")
    print(f"Predicted index: {top_idx}")
    print(f"Predicted class: {class_name}")
    print(f"Confidence: {confidence:.6f}")
    print("\nTop 10 predictions:")
    top10_idx = np.argsort(probs)[::-1][:10]
    for rank, i in enumerate(top10_idx, 1):
        cn_i = class_names[i] if i < len(class_names) else f"class_{i}"
        print(f"  {rank:>2}. {cn_i:<35}: {probs[i]*100:6.2f}%")
    print("========================================\n")
    # ─────────────────────────────────────────────────────────────────────────

    divider()
    print(f"{BOLD}       MEDICAL WASTE AI CLASSIFICATION{RESET}")
    divider()
    print()
    print(f"  Waste Item     : {BOLD}{label}{RESET}")
    print()
    print(f"  Waste Category : {category}")
    print()
    if bin_col in BIN_ANSI:
        col_code = BIN_ANSI[bin_col]
        print(f"  Bin Colour     : {col_code}{BOLD}{bin_col} BIN{RESET}")
    elif bin_col == "NOT BIOMEDICAL WASTE":
        print(f"  Bin Colour     : {BOLD}NOT BIOMEDICAL WASTE (Municipal Stream){RESET}")
    else:
        print(f"  Bin Colour     : {BOLD}Non-Biomedical / Unrecognized Waste{RESET}")
    print()
    print(f"  Confidence     : {BOLD}{pct:.2f}%{RESET}")
    print()
    print("  Disposal Guidance:")
    # Word-wrap description
    words = description.split()
    line = []
    for w in words:
        if sum(len(x) + 1 for x in line) + len(w) > 58:
            print("    " + " ".join(line))
            line = [w]
        else:
            line.append(w)
    if line:
        print("    " + " ".join(line))
    print()
    _print_topk(probs, class_names, k=TOP_K)
    divider()


def _print_topk(probs: np.ndarray, class_names: list, k: int = 5):
    import waste_mapping
    k = min(k, len(probs))
    top_idx = np.argsort(probs)[::-1][:k]
    print(f"  Top {k} Predictions:")
    print()
    for rank, idx in enumerate(top_idx, 1):
        cls = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        info = waste_mapping.get_waste_info(cls)
        lbl = info["label"] if info else cls.replace("_", " ").title()
        pct_k = probs[idx] * 100
        bar_w = int(pct_k / 5)
        bar = "#" * bar_w + "-" * max(0, 20 - bar_w)
        print(f"  {rank}. {lbl:<36} {pct_k:6.2f}%  [{bar}]")
    print()


# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("Example: python predict.py sample_images/used_gloves.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    if not pathlib.Path(image_path).exists():
        print(f"[ERROR] Image not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    # STEP 4: Load exact class names from training
    class_names = load_class_names()

    # Run inference
    raw_img, probs = load_model_and_predict(image_path, class_names)

    top_idx = int(np.argmax(probs))
    confidence = float(probs[top_idx])
    class_name = class_names[top_idx] if top_idx < len(class_names) else f"class_{top_idx}"
    print_result(class_name, confidence, probs, class_names, raw_img)


if __name__ == "__main__":
    main()
