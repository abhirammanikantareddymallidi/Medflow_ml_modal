"""
evaluate.py
===========
Evaluate the trained MobileNetV3-Large medical waste model on the
held-out test dataset (15% stratified split of Downloads/Dataset/Raw).

Usage:
    python evaluate.py

Outputs:
    results/confusion_matrix.png   — colour-mapped confusion matrix
    Prints full classification report, macro metrics, and class confusion analysis.
"""

import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = pathlib.Path(__file__).parent.resolve()
TORCH_MODEL_PATH = BASE_DIR / "models" / "medical_waste_mobilenetv3.pt"
KERAS_MODEL_PATH = BASE_DIR / "models" / "medical_waste_mobilenetv3.keras"
CLASSES_JSON = BASE_DIR / "models" / "classes.json"
CLASSES_TXT = BASE_DIR / "classes.txt"
DATASET_DIR = pathlib.Path(r"C:\Users\Abhiram\Downloads\Dataset\Raw")
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_classes() -> list:
    """Load class names: classes.json > checkpoint > classes.txt."""
    if CLASSES_JSON.exists():
        with open(CLASSES_JSON, "r", encoding="utf-8") as f:
            d = json.load(f)
        return [d[str(i)] for i in range(len(d))]

    if TORCH_MODEL_PATH.exists():
        try:
            ckpt = torch.load(str(TORCH_MODEL_PATH), map_location="cpu")
            if isinstance(ckpt, dict) and "class_names" in ckpt:
                return ckpt["class_names"]
        except Exception:
            pass

    if CLASSES_TXT.exists():
        with open(CLASSES_TXT, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    print("[ERROR] No class names found.", file=sys.stderr)
    sys.exit(1)


class MedicalWasteDataset(Dataset):
    def __init__(self, sample_list, class_to_idx, transform=None):
        self.samples = sample_list
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, cname = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", IMG_SIZE, color=(128, 128, 128))
        label = self.class_to_idx[cname]
        if self.transform:
            img = self.transform(img)
        return img, label


def get_test_loader(class_names: list):
    """Collect the 15% stratified test split from Downloads/Dataset/Raw."""
    if not DATASET_DIR.exists():
        print(f"[ERROR] Dataset directory not found: {DATASET_DIR}")
        sys.exit(1)

    samples = []
    for cname in class_names:
        cdir = DATASET_DIR / cname
        if not cdir.exists():
            continue
        for f in cdir.iterdir():
            if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS:
                samples.append((str(f), cname))

    labels = [s[1] for s in samples]
    _, temp_s = train_test_split(
        samples, test_size=0.30, random_state=RANDOM_SEED, stratify=labels
    )
    temp_labels = [s[1] for s in temp_s]
    _, test_s = train_test_split(
        temp_s, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_labels
    )

    class_to_idx = {c: i for i, c in enumerate(class_names)}

    eval_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_ds = MedicalWasteDataset(test_s, class_to_idx, transform=eval_transform)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return test_loader, len(test_s)


def load_model(class_names: list, device: torch.device):
    """Load MobileNetV3-Large model with dynamic classifier shape."""
    if not TORCH_MODEL_PATH.exists():
        print(f"[ERROR] Model file not found: {TORCH_MODEL_PATH}")
        sys.exit(1)

    checkpoint = torch.load(str(TORCH_MODEL_PATH), map_location="cpu")
    state_dict = (checkpoint["model_state_dict"]
                  if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
                  else checkpoint)

    hidden_dim = state_dict["classifier.0.weight"].shape[0] if "classifier.0.weight" in state_dict else 512
    num_classes = state_dict["classifier.3.weight"].shape[0] if "classifier.3.weight" in state_dict else len(class_names)

    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, hidden_dim),
        nn.Hardswish(),
        nn.Dropout(p=0.3),
        nn.Linear(hidden_dim, num_classes),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def save_confusion_matrix(cm: np.ndarray, class_names: list):
    """Save a labelled, colour-mapped confusion matrix image."""
    n = len(class_names)
    fig_size = max(12, min(20, n * 0.7))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
        linecolor="grey",
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(
        "Confusion Matrix — Medical Waste Classification (Test Set)",
        fontsize=13,
        fontweight="bold",
    )
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()

    out_path = RESULTS_DIR / "confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[INFO]  Confusion matrix saved -> {out_path}")


def print_metrics(y_true, y_pred, class_names):
    """Print full classification report, macro metrics, and check specific confusion."""
    print("\n" + "=" * 70)
    print("  CLASSIFICATION REPORT (15% Stratified Test Set)")
    print("=" * 70)
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    print(report)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("=" * 70)
    print(f"  Overall Test Accuracy : {acc * 100:.2f}%")
    print(f"  Macro Precision       : {prec * 100:.2f}%")
    print(f"  Macro Recall          : {rec * 100:.2f}%")
    print(f"  Macro F1-Score        : {f1 * 100:.2f}%")
    print("=" * 70 + "\n")

    # ── Critical check: Inspect Human Organs vs Water Bottles confusion ────
    print("=" * 70)
    print("  CRITICAL PAIR CONFUSION INSPECTION")
    print("=" * 70)
    cm = confusion_matrix(y_true, y_pred)
    name_to_idx = {c: i for i, c in enumerate(class_names)}

    if "human_organs" in name_to_idx and "waterbottles" in name_to_idx:
        ho_idx = name_to_idx["human_organs"]
        wb_idx = name_to_idx["waterbottles"]
        ho_as_wb = cm[ho_idx, wb_idx]
        wb_as_ho = cm[wb_idx, ho_idx]
        ho_total = cm[ho_idx].sum()
        ho_correct = cm[ho_idx, ho_idx]
        print(f"  Human Organs total test samples : {ho_total}")
        print(f"  Human Organs correctly predicted: {ho_correct}/{ho_total} ({ho_correct/ho_total*100:.1f}%)")
        print(f"  Human Organs misclassified as Water Bottles: {ho_as_wb} (0 expected)")
        print(f"  Water Bottles misclassified as Human Organs: {wb_as_ho} (0 expected)")
    print("=" * 70 + "\n")


def main():
    print("\n" + "=" * 70)
    print("  AI Medical Waste Classification — Comprehensive Evaluation")
    print("=" * 70 + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO]  Evaluation Device: {device}")

    class_names = load_classes()
    print(f"[INFO]  Classes: {len(class_names)}")

    test_loader, test_count = get_test_loader(class_names)
    print(f"[INFO]  Found {test_count} test images across {len(class_names)} classes.")

    model = load_model(class_names, device)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(lbls.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    print_metrics(all_labels, all_preds, class_names)

    cm = confusion_matrix(all_labels, all_preds)
    save_confusion_matrix(cm, class_names)

    print("[SUCCESS] Evaluation complete.")


if __name__ == "__main__":
    main()

