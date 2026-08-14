"""
auto_pipeline.py
----------------
Full automatic pipeline:
  1. UTKFace dataset తో quick model train చేయడం
  2. నీ videos నుండి faces crop చేయడం
  3. Trained model వాడి auto male/female classify చేయడం
  4. Final model re-train చేయడం

Usage:
    python auto_pipeline.py --videos /path/to/videos/ --utkface /path/to/UTKFace/
    python auto_pipeline.py --videos /path/to/videos/  # UTKFace లేకపోతే
"""

import cv2
import sys
import argparse
import shutil
import random
import numpy as np
from pathlib import Path

# Project root
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

FACES_MALE_DIR   = ROOT / "faces" / "male"
FACES_FEMALE_DIR = ROOT / "faces" / "female"
DATASET_DIR      = ROOT / "dataset"
MODELS_DIR       = ROOT / "models"

for d in [FACES_MALE_DIR, FACES_FEMALE_DIR,
          DATASET_DIR/"train"/"male", DATASET_DIR/"train"/"female",
          DATASET_DIR/"val"/"male",   DATASET_DIR/"val"/"female",
          MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# InsightFace Detector
# ─────────────────────────────────────────────

def load_detector():
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("[INFO] InsightFace detector ready")
    return app


def detect_and_crop(detector, image: np.ndarray, min_size: int = 30, padding: int = 15):
    faces  = detector.get(image)
    h, w   = image.shape[:2]
    crops  = []
    for face in faces:
        if face.det_score < 0.5:
            continue
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        if (x2-x1) < min_size or (y2-y1) < min_size:
            continue
        x1c = max(0, x1-padding); y1c = max(0, y1-padding)
        x2c = min(w, x2+padding); y2c = min(h, y2+padding)
        crop = image[y1c:y2c, x1c:x2c]
        if crop.size > 0:
            crops.append(cv2.resize(crop, (224, 224)))
    return crops


# ─────────────────────────────────────────────
# Step 1: UTKFace Dataset Prepare
# ─────────────────────────────────────────────

def prepare_utkface(utkface_dir: str, val_ratio: float = 0.2):
    print(f"\n{'='*55}")
    print("STEP 1: Preparing UTKFace Dataset")
    print(f"{'='*55}")

    utkface_path = Path(utkface_dir)
    images = [f for f in utkface_path.iterdir()
              if f.name.endswith('.jpg') or f.name.endswith('.png')]

    print(f"[INFO] Found {len(images)} images in UTKFace")

    male_imgs = []
    female_imgs = []
    skipped = 0

    for img_path in images:
        parts = img_path.stem.split("_")
        try:
            age    = int(parts[0])
            gender = int(parts[1])
        except (ValueError, IndexError):
            skipped += 1
            continue

        if age < 5 or age > 90:
            skipped += 1
            continue

        if gender == 0:
            male_imgs.append(img_path)
        elif gender == 1:
            female_imgs.append(img_path)
        else:
            skipped += 1

    print(f"[INFO] Male: {len(male_imgs)} | Female: {len(female_imgs)} | Skipped: {skipped}")

    random.seed(42)
    total_train = 0
    total_val   = 0

    for gender_label, imgs in [("male", male_imgs), ("female", female_imgs)]:
        random.shuffle(imgs)
        val_count  = max(1, int(len(imgs) * val_ratio))
        train_imgs = imgs[val_count:]
        val_imgs   = imgs[:val_count]

        for split, split_imgs in [("train", train_imgs), ("val", val_imgs)]:
            dst = DATASET_DIR / split / gender_label
            dst.mkdir(parents=True, exist_ok=True)
            for img in split_imgs:
                shutil.copy2(str(img), str(dst / img.name))

        print(f"  {gender_label:8} → Train: {len(train_imgs):5d} | Val: {val_count:4d}")
        total_train += len(train_imgs)
        total_val   += val_count

    print(f"[DONE] Total Train: {total_train} | Val: {total_val}")
    return total_train > 0


# ─────────────────────────────────────────────
# Step 2: Quick Model Train
# ─────────────────────────────────────────────

def train_model(epochs: int = 15, batch_size: int = 64):
    print(f"\n{'='*55}")
    print(f"STEP 2: Training Base Model ({epochs} epochs)")
    print(f"{'='*55}")

    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from train_model import GenderAgeModel, FaceDataset, MultiTaskLoss

    device = (torch.device("mps")  if torch.backends.mps.is_available() else
              torch.device("cuda") if torch.cuda.is_available() else
              torch.device("cpu"))
    print(f"[INFO] Device: {device}")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    train_ds = FaceDataset(str(DATASET_DIR / "train"), transform=train_tf)
    val_ds   = FaceDataset(str(DATASET_DIR / "val"),   transform=val_tf)

    if len(train_ds) == 0:
        print("[ERROR] No training data found!")
        return False

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model     = GenderAgeModel(pretrained=True).to(device)
    criterion = MultiTaskLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        t_loss = t_correct = t_total = 0
        for imgs, genders, ages in train_loader:
            imgs = imgs.to(device); genders = genders.to(device); ages = ages.to(device)
            optimizer.zero_grad()
            g_pred, a_pred       = model(imgs)
            loss, _, _           = criterion(g_pred, a_pred, genders, ages)
            loss.backward(); optimizer.step()
            t_loss += loss.item()
            _, preds = torch.max(g_pred, 1)
            t_correct += (preds == genders).sum().item()
            t_total   += genders.size(0)

        # Validate
        model.eval()
        v_loss = v_correct = v_total = 0
        with torch.no_grad():
            for imgs, genders, ages in val_loader:
                imgs = imgs.to(device); genders = genders.to(device); ages = ages.to(device)
                g_pred, a_pred = model(imgs)
                loss, _, _     = criterion(g_pred, a_pred, genders, ages)
                v_loss += loss.item()
                _, preds = torch.max(g_pred, 1)
                v_correct += (preds == genders).sum().item()
                v_total   += genders.size(0)

        scheduler.step()

        tl = round(t_loss / len(train_loader), 4)
        vl = round(v_loss / len(val_loader),   4) if len(val_loader) > 0 else 0
        ta = round(t_correct / t_total * 100,  2) if t_total > 0 else 0
        va = round(v_correct / v_total * 100,  2) if v_total > 0 else 0

        print(f"  Epoch {epoch:2d}/{epochs} | Train Loss: {tl} Acc: {ta}% | Val Loss: {vl} Acc: {va}%")

        if vl < best_val_loss:
            best_val_loss = vl
            torch.save(model.state_dict(), str(MODELS_DIR / "best_model.pth"))

    torch.save(model.state_dict(), str(MODELS_DIR / "final_model.pth"))
    print(f"[DONE] Model saved → models/best_model.pth (val_loss: {best_val_loss:.4f})")
    return True


# ─────────────────────────────────────────────
# Step 3: Auto-classify Videos
# ─────────────────────────────────────────────

def auto_classify_videos(videos_dir: str, detector, confidence_threshold: float = 0.75):
    print(f"\n{'='*55}")
    print("STEP 3: Auto-classifying Faces from Videos")
    print(f"{'='*55}")

    import torch
    from torchvision import transforms
    from PIL import Image
    from train_model import GenderAgeModel

    model_path = MODELS_DIR / "best_model.pth"
    if not model_path.exists():
        print("[ERROR] Model not found! Train first.")
        return 0, 0

    device = (torch.device("mps")  if torch.backends.mps.is_available() else
              torch.device("cuda") if torch.cuda.is_available() else
              torch.device("cpu"))

    model = GenderAgeModel(pretrained=False).to(device)
    model.load_state_dict(torch.load(str(model_path), map_location=device))
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    videos_path = Path(videos_dir)
    video_exts  = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}
    video_files = [f for f in videos_path.iterdir() if f.suffix.lower() in video_exts]

    if not video_files:
        print(f"[ERROR] No videos found in {videos_dir}")
        return 0, 0

    print(f"[INFO] Found {len(video_files)} videos")
    print(f"[INFO] Confidence threshold: {confidence_threshold*100:.0f}%")

    total_male   = 0
    total_female = 0
    total_skip   = 0

    for video_path in video_files:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            continue

        fps          = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # 1 frame per second
        interval     = max(1, int(fps))
        video_prefix = video_path.stem[:20].replace(" ", "_")

        print(f"\n[VIDEO] {video_path.name} ({total_frames} frames, {fps:.0f}fps)")

        frame_count = saved = 0
        v_male = v_female = v_skip = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % interval == 0:
                crops = detect_and_crop(detector, frame)

                for i, crop in enumerate(crops):
                    # Predict gender
                    face_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    tensor   = tf(Image.fromarray(face_rgb)).unsqueeze(0).to(device)

                    with torch.no_grad():
                        g_logits, _ = model(tensor)

                    probs      = torch.softmax(g_logits, dim=1)[0]
                    male_prob  = float(probs[0])
                    female_prob= float(probs[1])
                    confidence = max(male_prob, female_prob)

                    # Low confidence → skip
                    if confidence < confidence_threshold:
                        v_skip += 1
                        total_skip += 1
                        continue

                    fname = f"{video_prefix}_f{frame_count:06d}_face{i:02d}.jpg"

                    if male_prob > female_prob:
                        cv2.imwrite(str(FACES_MALE_DIR / fname), crop)
                        v_male += 1; total_male += 1
                    else:
                        cv2.imwrite(str(FACES_FEMALE_DIR / fname), crop)
                        v_female += 1; total_female += 1

                    saved += 1

            frame_count += 1

        cap.release()
        print(f"  Male: {v_male} | Female: {v_female} | Skipped (low conf): {v_skip}")

    print(f"\n[DONE] Total → Male: {total_male} | Female: {total_female} | Skipped: {total_skip}")
    return total_male, total_female


# ─────────────────────────────────────────────
# Step 4: Re-train with Combined Data
# ─────────────────────────────────────────────

def add_to_dataset_and_retrain(epochs: int = 25, batch_size: int = 32):
    print(f"\n{'='*55}")
    print("STEP 4: Adding New Faces to Dataset + Re-training")
    print(f"{'='*55}")

    male_imgs   = list(FACES_MALE_DIR.glob("*.jpg"))
    female_imgs = list(FACES_FEMALE_DIR.glob("*.jpg"))

    print(f"[INFO] New faces → Male: {len(male_imgs)} | Female: {len(female_imgs)}")

    if not male_imgs and not female_imgs:
        print("[WARN] No new faces to add, skipping re-train")
        return

    random.seed(123)
    for gender_label, imgs in [("male", male_imgs), ("female", female_imgs)]:
        random.shuffle(imgs)
        val_count  = max(1, int(len(imgs) * 0.2))
        train_imgs = imgs[val_count:]
        val_imgs   = imgs[:val_count]

        for split, split_imgs in [("train", train_imgs), ("val", val_imgs)]:
            dst = DATASET_DIR / split / gender_label
            dst.mkdir(parents=True, exist_ok=True)
            for img in split_imgs:
                dst_file = dst / img.name
                if not dst_file.exists():
                    shutil.copy2(str(img), str(dst_file))

        print(f"  Added {gender_label}: Train +{len(train_imgs)} | Val +{val_count}")

    # Re-train
    train_model(epochs=epochs, batch_size=batch_size)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Auto Pipeline: Videos → Train")
    parser.add_argument("--videos",    required=True,  help="Videos folder path")
    parser.add_argument("--utkface",   default=None,   help="UTKFace dataset folder (optional)")
    parser.add_argument("--base_epochs",  type=int, default=15,  help="Base model training epochs (default: 15)")
    parser.add_argument("--final_epochs", type=int, default=25,  help="Final re-train epochs (default: 25)")
    parser.add_argument("--confidence",   type=float, default=0.75, help="Min confidence for auto-classify (default: 0.75)")
    parser.add_argument("--skip_train",   action="store_true", help="Skip base training (use existing model)")
    args = parser.parse_args()

    print("\n" + "="*55)
    print("  AUTO PIPELINE — CCTV Face Gender Training")
    print("="*55)

    # Step 1 — UTKFace prepare (if provided)
    if args.utkface and not args.skip_train:
        ok = prepare_utkface(args.utkface)
        if not ok:
            print("[ERROR] UTKFace prepare failed")
            return

        # Step 2 — Base model train
        ok = train_model(epochs=args.base_epochs, batch_size=64)
        if not ok:
            print("[ERROR] Base model training failed")
            return
    elif not args.skip_train:
        model_path = MODELS_DIR / "best_model.pth"
        if not model_path.exists():
            print("[ERROR] No model found and no UTKFace provided!")
            print("  Use --utkface /path/to/UTKFace/ to train base model first")
            print("  Or use --skip_train if model already exists")
            return
        print("[INFO] Using existing model for classification")

    # Step 3 — Load detector + auto-classify videos
    print("\n[INFO] Loading InsightFace detector...")
    detector = load_detector()

    male_count, female_count = auto_classify_videos(
        args.videos, detector, args.confidence
    )

    if male_count == 0 and female_count == 0:
        print("[WARN] No faces classified. Try lowering --confidence threshold")
        return

    # Step 4 — Re-train with combined data
    add_to_dataset_and_retrain(epochs=args.final_epochs)

    print(f"\n{'='*55}")
    print("  PIPELINE COMPLETE!")
    print(f"  Male faces collected  : {male_count}")
    print(f"  Female faces collected: {female_count}")
    print(f"  Model saved           : models/best_model.pth")
    print(f"{'='*55}")
    print("\n[NEXT] Web app లో Predict tab వాడవచ్చు!")


if __name__ == "__main__":
    main()
