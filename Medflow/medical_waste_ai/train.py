"""
train.py
========
AI Medical Waste Classification — MobileNetV3-Large Training Pipeline
"""

import copy
import os
import pathlib
import random
import sys
import warnings

# Suppress framework informational warnings
warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# 1. CONFIGURATION & PATHS
# ==============================================================================
DATASET_DIR = r"C:\Users\Abhiram\Downloads\Dataset"
BASE_DIR = pathlib.Path(__file__).parent.resolve()
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
CLASSES_FILE = BASE_DIR / "classes.txt"
MODEL_PATH = MODELS_DIR / "medical_waste_mobilenetv3.pt"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Training Hyper-parameters
IMG_SIZE = 224
BATCH_SIZE = 32
RANDOM_SEED = 42
HEAD_EPOCHS = 15  # Phase 1: Train head only
FINETUNE_EPOCHS = 10  # Phase 2: Fine-tune backbone
HEAD_LR = 1e-3  # Initial learning rate for classifier head
FINETUNE_LR = 1e-5  # Low learning rate for fine-tuning
EARLY_STOP_PATIENCE = 5
REDUCE_LR_PATIENCE = 2
NUM_WORKERS = 0  # 0 on Windows for safe multi-threading

# Set deterministic random seeds
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def scan_dataset(root_path: str):
    root = pathlib.Path(root_path)
    if not root.exists():
        print(f"[ERROR] Dataset directory not found: {root_path}", flush=True)
        sys.exit(1)

    subdirs = [d for d in root.iterdir() if d.is_dir()]
    if any(d.name.lower() == "raw" for d in subdirs):
        target_dir = root / "Raw"
        print(f"[INFO] Detected 'Raw' dataset folder -> Using {target_dir}", flush=True)
    else:
        target_dir = root

    class_dirs = sorted([d for d in target_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        print(f"[ERROR] No class directories found in {target_dir}", flush=True)
        sys.exit(1)

    samples = []
    class_counts = {}
    class_names = [d.name for d in class_dirs]

    print("\n" + "=" * 60, flush=True)
    print("  SCANNING DATASET CLASSES & IMAGES", flush=True)
    print("=" * 60, flush=True)

    for cdir in class_dirs:
        cname = cdir.name
        img_paths = [
            p for p in cdir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        ]
        count = len(img_paths)
        class_counts[cname] = count
        print(f"  - {cname:<35} : {count:>5} images", flush=True)
        for p in img_paths:
            samples.append((str(p), cname))

    print("-" * 60, flush=True)
    print(f"  Total Classes: {len(class_names)}", flush=True)
    print(f"  Total Images : {len(samples)}", flush=True)
    print("=" * 60 + "\n", flush=True)

    if len(samples) == 0:
        print("[ERROR] No valid images (JPG/JPEG/PNG/WEBP) found in dataset!", flush=True)
        sys.exit(1)

    return samples, class_names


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
        except (OSError, ValueError, RuntimeError):
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=(128, 128, 128))

        label = self.class_to_idx[cname]
        if self.transform:
            img = self.transform(img)
        return img, label


def create_data_loaders(samples, class_names):
    labels = [s[1] for s in samples]

    train_samples, temp_samples = train_test_split(
        samples, test_size=0.30, random_state=RANDOM_SEED, stratify=labels
    )

    temp_labels = [s[1] for s in temp_samples]
    val_samples, test_samples = train_test_split(
        temp_samples, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_labels
    )

    print(f"[INFO] Dataset Split Summary (Seed: {RANDOM_SEED}):", flush=True)
    print(f"       * Train Samples : {len(train_samples):>6} (70%)", flush=True)
    print(f"       * Val Samples   : {len(val_samples):>6} (15%)", flush=True)
    print(f"       * Test Samples  : {len(test_samples):>6} (15%)", flush=True)

    class_to_idx = {c: i for i, c in enumerate(class_names)}

    train_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = MedicalWasteDataset(train_samples, class_to_idx, transform=train_transform)
    val_ds = MedicalWasteDataset(val_samples, class_to_idx, transform=eval_transform)
    test_ds = MedicalWasteDataset(test_samples, class_to_idx, transform=eval_transform)

    use_pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=use_pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_pin_memory
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        len(train_samples),
        len(val_samples),
        len(test_samples),
    )


def get_mobilenetv3_large(num_classes: int, existing_checkpoint_path=None):
    print(f"\n[INFO] Initializing MobileNetV3-Large for {num_classes} classes...", flush=True)
    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)

    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 1024),
        nn.Hardswish(),
        nn.Dropout(p=0.3),
        nn.Linear(1024, num_classes),
    )

    if existing_checkpoint_path and os.path.exists(existing_checkpoint_path):
        print(f"[INFO] Checking existing checkpoint at {existing_checkpoint_path}...", flush=True)
        try:
            ckpt = torch.load(existing_checkpoint_path, map_location="cpu")
            state_dict = ckpt.get("model_state_dict", ckpt)
            ckpt_classes = ckpt.get("num_classes", None)
            if ckpt_classes == num_classes:
                model.load_state_dict(state_dict, strict=True)
                print("[SUCCESS] Loaded existing model weights for continued training.", flush=True)
            else:
                filtered_state_dict = {
                    k: v for k, v in state_dict.items() if not k.startswith("classifier")
                }
                model.load_state_dict(filtered_state_dict, strict=False)
                print("[INFO] Adapted backbone weights from checkpoint to new class count.", flush=True)
        except (OSError, RuntimeError, KeyError) as e:
            print(f"[WARN] Starting fresh with ImageNet weights ({e}).", flush=True)

    return model


def train_epoch(model, dataloader, criterion, optimizer, device, epoch_idx, total_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    total_batches = len(dataloader)

    for b_idx, (images, labels) in enumerate(dataloader, 1):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += labels.size(0)

        if b_idx % 25 == 0 or b_idx == total_batches:
            batch_acc = (correct / total) * 100
            sys.stdout.write(
                f"\r   Epoch [{epoch_idx:02d}/{total_epochs:02d}] Batch [{b_idx:>3}/{total_batches}] "
                f"- Running Loss: {running_loss / total:.4f} | Running Acc: {batch_acc:5.1f}%"
            )
            sys.stdout.flush()

    print(flush=True)
    return running_loss / max(1, total), correct / max(1, total)


def evaluate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data).item()
            total += labels.size(0)

    return running_loss / max(1, total), correct / max(1, total)


def run_training_phase(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    criterion,
    epochs,
    phase_name,
    device,
    best_val_acc,
    best_weights,
):
    print("\n" + "=" * 60, flush=True)
    print(f"  {phase_name.upper()} (Max Epochs: {epochs})", flush=True)
    print("=" * 60, flush=True)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        t_loss, t_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch, epochs)
        v_loss, v_acc = evaluate_epoch(model, val_loader, criterion, device)

        scheduler.step(v_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        print(
            f"   -> Epoch Result: Train Acc: {t_acc*100:5.2f}% | Val Acc: {v_acc*100:5.2f}% | "
            f"Val Loss: {v_loss:.4f} | LR: {current_lr:.1e}",
            flush=True,
        )

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
            print(f"   --> [ModelCheckpoint] Saved Best Model (Val Acc: {v_acc*100:.2f}%)", flush=True)
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(
                f"\n[EarlyStopping] Stopped phase after {EARLY_STOP_PATIENCE} non-improving epochs.",
                flush=True,
            )
            break

    return history, best_val_acc, best_weights


def evaluate_test_set(model, test_loader, class_names, device):
    print("\n" + "=" * 60, flush=True)
    print("  EVALUATION ON HELD-OUT TEST DATASET (15%)", flush=True)
    print("=" * 60, flush=True)

    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds, all_labels = np.array(all_preds), np.array(all_labels)
    test_acc = accuracy_score(all_labels, all_preds)

    print("\nClassification Report:\n", flush=True)
    print(
        classification_report(
            all_labels, all_preds, target_names=class_names, digits=4, zero_division=0
        ),
        flush=True,
    )

    cm = confusion_matrix(all_labels, all_preds)
    fig_size = max(10, min(18, len(class_names) * 0.6))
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
        linecolor="gray",
    )
    ax.set_title("Confusion Matrix — Test Dataset", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=12, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()

    cm_path = RESULTS_DIR / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Confusion matrix saved -> {cm_path}", flush=True)

    return test_acc


def save_training_plots(all_train_acc, all_val_acc, all_train_loss, all_val_loss, split_epoch):
    epochs = range(1, len(all_train_acc) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, [a * 100 for a in all_train_acc], "b-o", markersize=4, label="Train Accuracy")
    ax.plot(epochs, [a * 100 for a in all_val_acc], "r-o", markersize=4, label="Val Accuracy")
    if split_epoch < len(epochs):
        ax.axvline(split_epoch + 0.5, color="gray", linestyle="--", label="Fine-Tuning Start")
    ax.set_title("Training & Validation Accuracy", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "accuracy.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, all_train_loss, "b-o", markersize=4, label="Train Loss")
    ax.plot(epochs, all_val_loss, "r-o", markersize=4, label="Val Loss")
    if split_epoch < len(epochs):
        ax.axvline(split_epoch + 0.5, color="gray", linestyle="--", label="Fine-Tuning Start")
    ax.set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "loss.png", dpi=150)
    plt.close(fig)

    print(f"[INFO] Accuracy & Loss curves saved -> {RESULTS_DIR}", flush=True)


def main():
    print("\n" + "=" * 60, flush=True)
    print("  AI MEDICAL WASTE CLASSIFICATION — MOBILENETV3-LARGE", flush=True)
    print("=" * 60, flush=True)
    print(f"Dataset Path : {DATASET_DIR}", flush=True)
    print(f"Output Model : {MODEL_PATH}", flush=True)

    samples, class_names = scan_dataset(DATASET_DIR)
    num_classes = len(class_names)

    with open(CLASSES_FILE, "w", encoding="utf-8") as f:
        f.writelines(c + "\n" for c in class_names)
    print(f"[INFO] Saved class names list -> {CLASSES_FILE}", flush=True)

    train_loader, val_loader, test_loader, n_train, n_val, n_test = create_data_loaders(
        samples, class_names
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"       GPU Model: {torch.cuda.get_device_name(0)}", flush=True)

    model = get_mobilenetv3_large(num_classes, existing_checkpoint_path=str(MODEL_PATH))
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    # --- Phase 1: Train Head ---
    print("\n[PHASE 1] Freezing MobileNetV3 backbone features...", flush=True)
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    optimizer_head = optim.Adam(model.classifier.parameters(), lr=HEAD_LR)
    scheduler_head = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_head, mode="min", factor=0.5, patience=REDUCE_LR_PATIENCE
    )

    hist_head, best_val_acc, best_weights = run_training_phase(
        model,
        train_loader,
        val_loader,
        optimizer_head,
        scheduler_head,
        criterion,
        HEAD_EPOCHS,
        "Phase 1: Classification Head Training",
        device,
        best_val_acc,
        best_weights,
    )

    # --- Phase 2: Fine-Tuning ---
    print("\n[PHASE 2] Unfreezing last MobileNetV3 backbone layers for fine-tuning...", flush=True)
    total_blocks = len(model.features)
    unfreeze_from = max(0, total_blocks - 4)
    for i, block in enumerate(model.features):
        for param in block.parameters():
            param.requires_grad = i >= unfreeze_from

    optimizer_ft = optim.Adam(
        [
            {
                "params": [
                    p
                    for i, block in enumerate(model.features)
                    if i >= unfreeze_from
                    for p in block.parameters()
                ],
                "lr": FINETUNE_LR,
            },
            {"params": model.classifier.parameters(), "lr": FINETUNE_LR * 5},
        ]
    )
    scheduler_ft = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_ft, mode="min", factor=0.5, patience=REDUCE_LR_PATIENCE
    )

    model.load_state_dict(best_weights)

    hist_ft, best_val_acc, best_weights = run_training_phase(
        model,
        train_loader,
        val_loader,
        optimizer_ft,
        scheduler_ft,
        criterion,
        FINETUNE_EPOCHS,
        "Phase 2: Fine-Tuning Backbone",
        device,
        best_val_acc,
        best_weights,
    )

    all_train_acc = hist_head["train_acc"] + hist_ft["train_acc"]
    all_val_acc = hist_head["val_acc"] + hist_ft["val_acc"]
    all_train_loss = hist_head["train_loss"] + hist_ft["train_loss"]
    all_val_loss = hist_head["val_loss"] + hist_ft["val_loss"]
    split_epoch = len(hist_head["train_acc"])

    save_training_plots(all_train_acc, all_val_acc, all_train_loss, all_val_loss, split_epoch)

    # --- Final Test Evaluation ---
    model.load_state_dict(best_weights)
    test_acc = evaluate_test_set(model, test_loader, class_names, device)

    # Save final model
    torch.save(
        {
            "model_state_dict": best_weights,
            "class_names": class_names,
            "num_classes": num_classes,
            "best_val_acc": best_val_acc,
            "test_acc": test_acc,
        },
        MODEL_PATH,
    )

    # Completion Summary Box
    print("\n" + "=" * 40, flush=True)
    print("        TRAINING COMPLETED", flush=True)
    print("=" * 40, flush=True)
    print(flush=True)
    print("Dataset:", flush=True)
    print(DATASET_DIR, flush=True)
    print(flush=True)
    print(f"Number of Classes: {num_classes}", flush=True)
    print(flush=True)
    print(f"Training Images: {n_train}", flush=True)
    print(f"Validation Images: {n_val}", flush=True)
    print(f"Testing Images: {n_test}", flush=True)
    print(flush=True)
    print(f"Best Validation Accuracy: {best_val_acc * 100:.2f}%", flush=True)
    print(f"Test Accuracy: {test_acc * 100:.2f}%", flush=True)
    print(flush=True)
    print("Model saved successfully.", flush=True)
    print(flush=True)
    print("=" * 40 + "\n", flush=True)


if __name__ == "__main__":
    main()
