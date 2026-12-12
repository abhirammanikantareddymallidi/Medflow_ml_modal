"""
verify_model.py
===============
Standalone script to confirm:
1. Model loads from checkpoint (not demo mode)
2. Predictions are NOT uniform (not 4.55%)
3. Class names and bin mappings are correct
4. Detected Item matches Top-1 prediction
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from waste_mapping import get_waste_info

TORCH_MODEL_PATH = pathlib.Path("models/medical_waste_mobilenetv3.pt")

print("=" * 60)
print("STEP 1: CHECKPOINT EXISTS?")
print("=" * 60)
print("  Path   :", TORCH_MODEL_PATH.resolve())
print("  Exists :", TORCH_MODEL_PATH.exists())
print()

assert TORCH_MODEL_PATH.exists(), "FATAL: checkpoint file not found!"

checkpoint = torch.load(str(TORCH_MODEL_PATH), map_location="cpu")
state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
saved_classes = checkpoint.get("class_names", None) if isinstance(checkpoint, dict) else None
hidden_dim = state_dict["classifier.0.weight"].shape[0]
num_classes = state_dict["classifier.3.weight"].shape[0]

print("=" * 60)
print("STEP 2: CHECKPOINT METADATA")
print("=" * 60)
print("  num_classes :", num_classes)
print("  hidden_dim  :", hidden_dim)
print("  class_names :", saved_classes)
print()

model = models.mobilenet_v3_large(weights=None)
in_features = model.classifier[0].in_features
model.classifier = nn.Sequential(
    nn.Linear(in_features, hidden_dim),
    nn.Hardswish(),
    nn.Dropout(0.3),
    nn.Linear(hidden_dim, num_classes),
)
model.load_state_dict(state_dict)
model.eval()

print("=" * 60)
print("STEP 3: MODEL ARCHITECTURE")
print("=" * 60)
dummy = torch.zeros(1, 3, 224, 224)
with torch.no_grad():
    out = model(dummy)
print("  Input shape  : (1, 3, 224, 224)")
print("  Output shape :", tuple(out.shape))
print()

tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

print("=" * 60)
print("STEP 4: SAMPLE IMAGE PREDICTIONS")
print("=" * 60)
sample_dir = pathlib.Path("sample_images")
if not sample_dir.exists():
    print("  No sample_images directory found -- skipping image tests.")
else:
    for img_f in sorted(sample_dir.glob("*.jpg")):
        img = Image.open(img_f).convert("RGB")
        t = tfm(img).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(t), dim=1)[0].numpy()
        top = int(np.argmax(probs))
        top_class = saved_classes[top] if saved_classes else ("class_" + str(top))
        info = get_waste_info(top_class)
        bin_col = info["bin"] if info else "UNKNOWN"
        label = info["label"] if info else top_class

        print()
        print("  Image:", img_f.name)
        print("  Predicted Class :", top_class)
        print("  Detected Item   :", label)
        print("  Confidence      :", round(probs[top] * 100, 2), "%")
        print("  Bin             :", bin_col)
        print("  Prob sum        :", round(float(probs.sum()), 6), "  (should be 1.0)")
        print("  Prob min/max    :", round(float(probs.min()), 4), "/", round(float(probs.max()), 4))
        if probs.max() < 0.06:
            print("  *** UNIFORM DIST BUG PRESENT ***")
        else:
            print("  Distribution    : OK (non-uniform)")

        print("  Top-5:")
        top5 = probs.argsort()[::-1][:5]
        for rank, idx in enumerate(top5, 1):
            cn = saved_classes[idx] if saved_classes else ("class_" + str(idx))
            info_i = get_waste_info(cn)
            lbl_i = info_i["label"] if info_i else cn
            mark = " <<< DETECTED ITEM" if rank == 1 else ""
            print("    " + str(rank) + ". " + lbl_i.ljust(40) + str(round(probs[idx] * 100, 3)).rjust(8) + "%" + mark)

print()
print("=" * 60)
print("STEP 5: FULL CLASS -> BIN MAPPING")
print("=" * 60)
if saved_classes:
    for cls in saved_classes:
        info = get_waste_info(cls)
        bin_col = info["bin"] if info else "MISSING"
        cat = info["category"] if info else "MISSING"
        print(" ", cls.ljust(38), "->", cat.ljust(45), "->", bin_col)

print()
print("=" * 60)
print("VERIFICATION COMPLETE")
print("=" * 60)
