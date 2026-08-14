"""
train_model.py
--------------
Multi-task CNN model train చేస్తుంది:
  - Gender Classification  → Male / Female
  - Age Estimation         → 0–100 (regression)

Architecture:
  MobileNetV2 (pretrained ImageNet) → Gender Head + Age Head

Usage:
    python train_model.py
    python train_model.py --epochs 30 --batch_size 32 --lr 0.0001
    python train_model.py --resume models/best_model.pth
"""

import os
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import numpy as np


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

# M4 Mac → MPS, Nvidia → CUDA, else CPU
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
IMAGE_SIZE  = 224
NUM_WORKERS = 4 if torch.cuda.is_available() else 0


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class FaceDataset(Dataset):
    """
    dataset/train/ లేదా dataset/val/ నుండి images load చేస్తుంది.

    Folder structure:
        dataset/train/male/    → gender=0, age filename నుండి తీస్తాం
        dataset/train/female/  → gender=1

    Image naming conventions supported:
        1. UTKFace format   : 25_0_2_xxxx.jpg  → age=25, gender=0
        2. Generic format   : any_name.jpg      → age=-1 (unknown), gender from folder
    """

    def __init__(self, root_dir: str, transform=None, age_unknown_default: int = 30):
        self.transform            = transform
        self.age_unknown_default  = age_unknown_default
        self.samples              = []   # list of (img_path, gender, age)

        root_dir = Path(root_dir)

        for gender_label, gender_idx in [("male", 0), ("female", 1)]:
            gender_dir = root_dir / gender_label
            if not gender_dir.exists():
                print(f"[WARN] {gender_dir} కనిపించలేదు, skip చేస్తున్నాం")
                continue

            for img_path in gender_dir.iterdir():
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    continue

                age = self._parse_age(img_path.stem)
                self.samples.append((str(img_path), gender_idx, age))

        print(f"[INFO] {root_dir.name}: {len(self.samples)} samples loaded")
        self._print_stats()

    def _parse_age(self, filename: str) -> int:
        """UTKFace format నుండి age తీయడం: age_gender_race_date"""
        parts = filename.split("_")
        try:
            age = int(parts[0])
            if 0 <= age <= 116:
                return age
        except (ValueError, IndexError):
            pass
        return self.age_unknown_default   # Unknown age → default value

    def _print_stats(self):
        males   = sum(1 for _, g, _ in self.samples if g == 0)
        females = sum(1 for _, g, _ in self.samples if g == 1)
        ages    = [a for _, _, a in self.samples]
        print(f"        Male: {males} | Female: {females} | "
              f"Avg Age: {np.mean(ages):.1f}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, gender, age = self.samples[idx]

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        gender_tensor = torch.tensor(gender, dtype=torch.long)
        age_tensor    = torch.tensor(age / 100.0, dtype=torch.float32)  # Normalize 0–1

        return img, gender_tensor, age_tensor


# ─────────────────────────────────────────────
# Model Architecture
# ─────────────────────────────────────────────

class GenderAgeModel(nn.Module):
    """
    MobileNetV2 backbone తో Multi-task model:
      ┌─ Gender Head → 2 classes (Male/Female)
      └─ Age Head    → 1 value  (0.0 – 1.0, then ×100)
    """

    def __init__(self, pretrained: bool = True):
        super(GenderAgeModel, self).__init__()

        # Backbone — MobileNetV2 (lightweight, CCTV కి suitable)
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)

        # Last classifier తీసేసి backbone features మాత్రమే ఉంచడం
        self.features    = backbone.features
        self.avgpool     = nn.AdaptiveAvgPool2d((1, 1))
        feature_dim      = backbone.last_channel  # 1280

        # Shared intermediate layer
        self.shared_fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )

        # Gender Head
        self.gender_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2)          # Male=0, Female=1
        )

        # Age Head
        self.age_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()               # Output: 0.0–1.0 (×100 = age)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        shared = self.shared_fc(x)

        gender_out = self.gender_head(shared)        # [B, 2]
        age_out    = self.age_head(shared).squeeze() # [B]

        return gender_out, age_out


# ─────────────────────────────────────────────
# Loss Function
# ─────────────────────────────────────────────

class MultiTaskLoss(nn.Module):
    """
    Gender loss + Age loss ని combine చేస్తుంది.
    α × CrossEntropy(gender) + β × MSE(age)
    """

    def __init__(self, gender_weight: float = 1.0, age_weight: float = 1.0):
        super().__init__()
        self.gender_loss_fn = nn.CrossEntropyLoss()
        self.age_loss_fn    = nn.MSELoss()
        self.gender_weight  = gender_weight
        self.age_weight     = age_weight

    def forward(self, gender_pred, age_pred, gender_true, age_true):
        gender_loss = self.gender_loss_fn(gender_pred, gender_true)
        age_loss    = self.age_loss_fn(age_pred, age_true)
        total_loss  = self.gender_weight * gender_loss + self.age_weight * age_loss
        return total_loss, gender_loss, age_loss


# ─────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomGrayscale(p=0.05),   # CCTV grayscale footage కోసం
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, val_transform


# ─────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, epoch):
    model.train()
    total_loss     = 0.0
    gender_correct = 0
    total_samples  = 0
    age_errors     = []

    for batch_idx, (images, genders, ages) in enumerate(loader):
        images  = images.to(DEVICE)
        genders = genders.to(DEVICE)
        ages    = ages.to(DEVICE)

        optimizer.zero_grad()

        gender_pred, age_pred = model(images)
        loss, g_loss, a_loss  = criterion(gender_pred, age_pred, genders, ages)

        loss.backward()
        optimizer.step()

        # Metrics
        total_loss += loss.item()
        _, predicted = torch.max(gender_pred, 1)
        gender_correct += (predicted == genders).sum().item()
        total_samples  += genders.size(0)

        age_pred_actual  = age_pred.detach().cpu() * 100
        ages_actual      = ages.detach().cpu() * 100
        age_errors.extend((age_pred_actual - ages_actual).abs().tolist())

        if (batch_idx + 1) % 20 == 0:
            print(f"  Epoch {epoch} | Batch {batch_idx+1}/{len(loader)} | "
                  f"Loss: {loss.item():.4f} | "
                  f"G_Loss: {g_loss.item():.4f} | A_Loss: {a_loss.item():.4f}")

    avg_loss       = total_loss / len(loader)
    gender_acc     = gender_correct / total_samples * 100
    mean_age_error = np.mean(age_errors) if age_errors else 0.0

    return avg_loss, gender_acc, mean_age_error


def validate(model, loader, criterion):
    model.eval()
    total_loss     = 0.0
    gender_correct = 0
    total_samples  = 0
    age_errors     = []

    with torch.no_grad():
        for images, genders, ages in loader:
            images  = images.to(DEVICE)
            genders = genders.to(DEVICE)
            ages    = ages.to(DEVICE)

            gender_pred, age_pred = model(images)
            loss, _, _            = criterion(gender_pred, age_pred, genders, ages)

            total_loss += loss.item()
            _, predicted = torch.max(gender_pred, 1)
            gender_correct += (predicted == genders).sum().item()
            total_samples  += genders.size(0)

            age_pred_actual  = age_pred.cpu() * 100
            ages_actual      = ages.cpu() * 100
            age_errors.extend((age_pred_actual - ages_actual).abs().tolist())

    avg_loss       = total_loss / len(loader)
    gender_acc     = gender_correct / total_samples * 100
    mean_age_error = np.mean(age_errors) if age_errors else 0.0

    return avg_loss, gender_acc, mean_age_error


# ─────────────────────────────────────────────
# Main Training
# ─────────────────────────────────────────────

def train(args):
    print(f"\n{'='*60}")
    print(f"  CCTV Face — Gender + Age Model Training")
    print(f"{'='*60}")
    print(f"  Device     : {DEVICE}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch Size : {args.batch_size}")
    print(f"  LR         : {args.lr}")
    print(f"{'='*60}\n")

    # ── Datasets ──────────────────────────────
    train_tf, val_tf = get_transforms()

    train_dataset = FaceDataset("dataset/train", transform=train_tf)
    val_dataset   = FaceDataset("dataset/val",   transform=val_tf)

    if len(train_dataset) == 0:
        print("[ERROR] Training data కనిపించలేదు!")
        print("[INFO]  ముందు organize_dataset.py run చేయి")
        return

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    # ── Model ─────────────────────────────────
    model = GenderAgeModel(pretrained=True).to(DEVICE)

    if args.resume:
        ckpt_path = Path(args.resume)
        if ckpt_path.exists():
            model.load_state_dict(torch.load(str(ckpt_path), map_location=DEVICE))
            print(f"[INFO] Resumed from: {ckpt_path}")
        else:
            print(f"[WARN] Checkpoint కనిపించలేదు: {ckpt_path}")

    # ── Optimizer & Scheduler ─────────────────
    criterion = MultiTaskLoss(gender_weight=1.0, age_weight=1.0)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── Training Loop ─────────────────────────
    models_dir  = Path("models")
    models_dir.mkdir(exist_ok=True)

    best_val_loss = float("inf")
    best_epoch    = 0
    history       = []

    print(f"[INFO] Training started...\n")

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        # Train
        train_loss, train_gender_acc, train_mae = train_one_epoch(
            model, train_loader, optimizer, criterion, epoch
        )

        # Validate
        val_loss, val_gender_acc, val_mae = validate(
            model, val_loader, criterion
        )

        scheduler.step()
        elapsed = time.time() - start_time

        # Log
        print(f"\n{'─'*60}")
        print(f"  Epoch [{epoch:3d}/{args.epochs}]  ({elapsed:.1f}s)")
        print(f"  Train → Loss: {train_loss:.4f} | Gender Acc: {train_gender_acc:.2f}% | Age MAE: {train_mae:.2f}y")
        print(f"  Val   → Loss: {val_loss:.4f} | Gender Acc: {val_gender_acc:.2f}% | Age MAE: {val_mae:.2f}y")
        print(f"{'─'*60}\n")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "val_loss": val_loss,
            "train_gender_acc": train_gender_acc, "val_gender_acc": val_gender_acc,
            "train_mae": train_mae, "val_mae": val_mae,
        })

        # Best model save చేయడం
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            best_path     = models_dir / "best_model.pth"
            torch.save(model.state_dict(), str(best_path))
            print(f"  [SAVED] Best model saved → {best_path} (val_loss: {val_loss:.4f})")

        # Checkpoint every 10 epochs
        if epoch % 10 == 0:
            ckpt_path = models_dir / f"checkpoint_epoch_{epoch}.pth"
            torch.save(model.state_dict(), str(ckpt_path))
            print(f"  [CKPT] Checkpoint saved → {ckpt_path}")

    # Final model save
    final_path = models_dir / "final_model.pth"
    torch.save(model.state_dict(), str(final_path))

    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Best Epoch    : {best_epoch}")
    print(f"  Best Val Loss : {best_val_loss:.4f}")
    print(f"  Final Model   : {final_path}")
    print(f"  Best Model    : models/best_model.pth")
    print(f"{'='*60}")
    print(f"\n[NEXT STEP] Predictions చేయడానికి:")
    print(f"  python predict.py --image your_photo.jpg")

    # Training history save
    _save_history(history, models_dir / "training_history.txt")


def _save_history(history: list, path: Path):
    with open(str(path), "w") as f:
        f.write("epoch,train_loss,val_loss,train_gender_acc,val_gender_acc,train_mae,val_mae\n")
        for h in history:
            f.write(
                f"{h['epoch']},{h['train_loss']:.4f},{h['val_loss']:.4f},"
                f"{h['train_gender_acc']:.2f},{h['val_gender_acc']:.2f},"
                f"{h['train_mae']:.2f},{h['val_mae']:.2f}\n"
            )
    print(f"[INFO] Training history saved → {path}")


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Gender + Age Multi-task Model Training"
    )
    parser.add_argument("--epochs",     type=int,   default=25,    help="Training epochs (default: 25)")
    parser.add_argument("--batch_size", type=int,   default=32,    help="Batch size (default: 32)")
    parser.add_argument("--lr",         type=float, default=1e-4,  help="Learning rate (default: 0.0001)")
    parser.add_argument("--resume",     type=str,   default=None,  help="Resume from checkpoint path")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
