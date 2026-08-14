"""
Age Classification Training
================================
Model   : EfficientNet-B0 (pretrained ImageNet)
Classes : 0-10, 10-20, 20-30, 30-40, 40-50, 50-60, 60+
Dataset : dataset/age_dataset/train/
          dataset/age_dataset/val/
Output  : new_weights/age_model.pth

Usage:
  python train_age.py
  python train_age.py --epochs 60 --batch_size 32 --lr 3e-4
"""

import os
import copy
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from tqdm import tqdm

# =====================================
# CONFIG
# =====================================

DATASET_DIR  = "dataset/age_dataset"
OUTPUT_DIR   = "new_weights"
BEST_MODEL   = os.path.join(OUTPUT_DIR, "age_model.pth")
CKPT_MODEL   = os.path.join(OUTPUT_DIR, "age_checkpoint.pth")

EPOCHS       = 60
BATCH_SIZE   = 32
LR           = 3e-4
WEIGHT_DECAY = 1e-4
IMG_SIZE     = 224
DROPOUT      = 0.4
PATIENCE     = 10   # early stopping

# =====================================
# TRANSFORMS
# =====================================

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# =====================================
# TRAIN
# =====================================

def train(epochs, batch_size, lr):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device     : {device}")

    train_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "train"), transform=train_tf)
    val_ds   = datasets.ImageFolder(os.path.join(DATASET_DIR, "val"),   transform=val_tf)
    classes  = train_ds.classes

    print(f"Classes    : {classes}")
    print(f"Train      : {len(train_ds)} images")
    print(f"Val        : {len(val_ds)}  images")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT),
        nn.Linear(model.classifier[1].in_features, len(classes))
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc   = 0.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    # Resume from checkpoint
    start_epoch = 1
    if os.path.exists(CKPT_MODEL):
        print(f"\nResuming from checkpoint: {CKPT_MODEL}")
        ckpt = torch.load(CKPT_MODEL, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_acc    = ckpt["best_acc"]
        best_state  = ckpt["best_state"]
        no_improve  = ckpt["no_improve"]
        print(f"Resumed from epoch {start_epoch}, best_acc={best_acc:.1f}%\n")

    print(f"\nTraining {epochs} epochs | batch={batch_size} | lr={lr}\n")
    print("=" * 70)

    for epoch in range(start_epoch, epochs + 1):

        # Train
        model.train()
        t_loss, t_correct = 0.0, 0
        for imgs, labels in tqdm(train_loader, desc=f"Ep {epoch:03d}/{epochs} [Train]", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            t_loss    += loss.item() * imgs.size(0)
            t_correct += (out.argmax(1) == labels).sum().item()
        scheduler.step()

        # Val
        model.eval()
        v_loss, v_correct = 0.0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out   = model(imgs)
                loss  = criterion(out, labels)
                v_loss    += loss.item() * imgs.size(0)
                v_correct += (out.argmax(1) == labels).sum().item()

        t_acc = t_correct / len(train_ds) * 100
        v_acc = v_correct / len(val_ds)   * 100

        marker = " ← best" if v_acc > best_acc else ""
        print(f"Ep {epoch:03d}/{epochs} | train_loss={t_loss/len(train_ds):.4f} acc={t_acc:.1f}% | "
              f"val_loss={v_loss/len(val_ds):.4f} acc={v_acc:.1f}%{marker}")

        if v_acc > best_acc:
            best_acc   = v_acc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            torch.save({
                "model_state_dict": best_state,
                "classes":          classes,
                "num_classes":      len(classes),
                "val_acc":          best_acc,
                "img_size":         IMG_SIZE,
                "architecture":     "efficientnet_b0",
            }, BEST_MODEL)
            print(f"  → Saved best model ({best_acc:.1f}%) → {BEST_MODEL}")
        else:
            no_improve += 1

        # Checkpoint
        torch.save({
            "epoch":      epoch,
            "model":      model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "scheduler":  scheduler.state_dict(),
            "best_acc":   best_acc,
            "best_state": best_state,
            "no_improve": no_improve,
        }, CKPT_MODEL)

        if no_improve >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    # Delete checkpoint
    if os.path.exists(CKPT_MODEL):
        os.remove(CKPT_MODEL)

    print("=" * 70)
    print(f"Training complete!")
    print(f"Best Val Accuracy : {best_acc:.1f}%")
    print(f"Saved → {BEST_MODEL}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=EPOCHS)
    parser.add_argument("--batch_size", type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",         type=float, default=LR)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.lr)
