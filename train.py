"""
Gender Classification Training
================================
Model    : EfficientNet-B0 (pretrained ImageNet)
Classes  : Male, Female
Dataset  : dataset/train/Male,   dataset/train/Female
           dataset/val/Male,     dataset/val/Female

Usage:
  python train.py
  python train.py --epochs 100 --batch_size 32 --lr 0.001
"""

import os
import argparse
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from tqdm import tqdm

from configs.config import (
    DATASET_DIR, WEIGHTS_DIR, BEST_MODEL, FINAL_MODEL,
    EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY, STEP_SIZE, GAMMA, DROPOUT
)
from utils.dataset import GenderDataset
from utils.transforms import train_transform, val_transform

os.makedirs(WEIGHTS_DIR, exist_ok=True)


def train(epochs, batch_size, lr):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")

    # Datasets
    train_dataset = GenderDataset(
        os.path.join(DATASET_DIR, "train"),
        transform=train_transform
    )
    val_dataset = GenderDataset(
        os.path.join(DATASET_DIR, "val"),
        transform=val_transform
    )

    print(f"Train      : {len(train_dataset)} images  {train_dataset.class_counts()}")
    print(f"Val        : {len(val_dataset)}  images  {val_dataset.class_counts()}")

    if len(train_dataset) == 0:
        print("\n[ERROR] No training images found!")
        print("Please add images to:")
        print("  dataset/train/Male/")
        print("  dataset/train/Female/")
        return

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)

    # Model — EfficientNet-B0 pretrained ImageNet
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT),
        nn.Linear(model.classifier[1].in_features, 2)
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=STEP_SIZE, gamma=GAMMA)

    best_acc            = 0.0
    best_state          = copy.deepcopy(model.state_dict())
    early_stop_patience = 30
    no_improve_count    = 0

    print(f"\nTraining {epochs} epochs | batch={batch_size} | lr={lr} | early_stop=30\n")
    print("=" * 65)

    for epoch in range(1, epochs + 1):

        # ---- TRAIN ----
        model.train()
        train_loss, train_correct = 0.0, 0

        for images, labels in tqdm(train_loader,
                                   desc=f"Epoch {epoch:03d}/{epochs} [Train]",
                                   leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item() * images.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()

        scheduler.step()

        # ---- VAL ----
        model.eval()
        val_loss, val_correct = 0.0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs     = model(images)
                loss        = criterion(outputs, labels)
                val_loss   += loss.item() * images.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = train_correct / len(train_dataset) * 100
        val_acc   = val_correct   / len(val_dataset)   * 100
        t_loss    = train_loss    / len(train_dataset)
        v_loss    = val_loss      / len(val_dataset)

        print(f"Epoch {epoch:03d}/{epochs} | "
              f"Train Loss: {t_loss:.4f} Acc: {train_acc:.1f}% | "
              f"Val Loss: {v_loss:.4f} Acc: {val_acc:.1f}%")

        # Save best
        if val_acc > best_acc:
            best_acc         = val_acc
            best_state       = copy.deepcopy(model.state_dict())
            no_improve_count = 0
            torch.save({
                "model":   best_state,
                "classes": GenderDataset.CLASSES,
                "val_acc": best_acc
            }, BEST_MODEL)
            print(f"  --> Best model saved (val_acc={best_acc:.1f}%)")
        else:
            no_improve_count += 1

        # Early stopping
        if no_improve_count >= early_stop_patience:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {early_stop_patience} epochs)")
            break

    # Save final
    torch.save({
        "model":   model.state_dict(),
        "classes": GenderDataset.CLASSES,
        "val_acc": val_acc
    }, FINAL_MODEL)

    print("=" * 65)
    print(f"\nTraining complete!")
    print(f"Best Val Accuracy : {best_acc:.1f}%")
    print(f"Saved → {BEST_MODEL}")
    print(f"Saved → {FINAL_MODEL}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gender Classification Training")
    parser.add_argument("--epochs",     type=int,   default=EPOCHS)
    parser.add_argument("--batch_size", type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",         type=float, default=LR)
    args = parser.parse_args()

    train(args.epochs, args.batch_size, args.lr)
