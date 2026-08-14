"""
organize_dataset.py
--------------------
Cropped faces ని చూసి Male/Female గా label చేసి
dataset folder structure లో organize చేస్తుంది.

రెండు modes ఉన్నాయి:
  1. interactive  — Terminal లో ఒక్కో image చూపించి m/f అడుగుతుంది
  2. auto_split   — Already labeled faces/male & faces/female నుండి
                    train/val split చేస్తుంది (80/20)

Usage:
    # Mode 1 — Manual labeling (faces/unknown లో ఉన్నవి label చేయడం)
    python organize_dataset.py --mode interactive --input faces/unknown/

    # Mode 2 — Auto split (faces/male, faces/female already ఉంటే)
    python organize_dataset.py --mode auto_split

    # UTKFace public dataset వాడుతుంటే
    python organize_dataset.py --mode utkface --input /path/to/UTKFace/
"""

import os
import cv2
import shutil
import random
import argparse
from pathlib import Path


# ─────────────────────────────────────────────
# Mode 1: Interactive Labeling
# ─────────────────────────────────────────────

def interactive_labeling(input_dir: str):
    """
    faces/unknown లో ఉన్న images ఒక్కో చూపించి
    user చేత male/female label చేయించడం.

    Keys:
        m → Male
        f → Female
        s → Skip
        q → Quit
    """
    input_dir  = Path(input_dir)
    male_dir   = Path("faces/male")
    female_dir = Path("faces/female")
    skip_dir   = Path("faces/skipped")

    male_dir.mkdir(parents=True, exist_ok=True)
    female_dir.mkdir(parents=True, exist_ok=True)
    skip_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [f for f in input_dir.iterdir() if f.suffix.lower() in image_extensions]

    if not images:
        print(f"[ERROR] {input_dir} లో images కనిపించలేదు!")
        return

    print(f"\n[INFO] మొత్తం {len(images)} faces label చేయాలి")
    print("[INFO] Controls:")
    print("  m → Male")
    print("  f → Female")
    print("  s → Skip")
    print("  q → Quit\n")

    labeled_male   = 0
    labeled_female = 0
    skipped        = 0

    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Display window లో show చేయడం
        display = cv2.resize(img, (300, 300))
        title   = f"Face {idx+1}/{len(images)} | m=Male  f=Female  s=Skip  q=Quit"
        cv2.imshow(title, display)

        while True:
            key = cv2.waitKey(0) & 0xFF

            if key == ord('m'):
                shutil.move(str(img_path), str(male_dir / img_path.name))
                labeled_male += 1
                print(f"[Male]   {img_path.name}")
                break

            elif key == ord('f'):
                shutil.move(str(img_path), str(female_dir / img_path.name))
                labeled_female += 1
                print(f"[Female] {img_path.name}")
                break

            elif key == ord('s'):
                shutil.move(str(img_path), str(skip_dir / img_path.name))
                skipped += 1
                print(f"[Skip]   {img_path.name}")
                break

            elif key == ord('q'):
                print("\n[INFO] Labeling quit చేసారు")
                cv2.destroyAllWindows()
                _print_summary(labeled_male, labeled_female, skipped)
                return

        cv2.destroyAllWindows()

    _print_summary(labeled_male, labeled_female, skipped)
    print("\n[NEXT STEP] ఇప్పుడు train/val split చేయి:")
    print("  python organize_dataset.py --mode auto_split")


def _print_summary(male, female, skipped):
    print(f"\n{'='*40}")
    print(f"[DONE] Labeling Complete!")
    print(f"  Male    : {male}")
    print(f"  Female  : {female}")
    print(f"  Skipped : {skipped}")
    print(f"{'='*40}")


# ─────────────────────────────────────────────
# Mode 2: Auto Train/Val Split
# ─────────────────────────────────────────────

def auto_split(male_dir: str = "faces/male", female_dir: str = "faces/female",
               val_ratio: float = 0.2):
    """
    faces/male + faces/female నుండి
    dataset/train/ + dataset/val/ గా split చేస్తుంది (80/20).
    """
    male_dir   = Path(male_dir)
    female_dir = Path(female_dir)

    splits = {"male": male_dir, "female": female_dir}

    print(f"\n[INFO] Train/Val split చేస్తున్నాం (Val ratio: {val_ratio*100:.0f}%)")

    total_train = 0
    total_val   = 0

    for gender, src_dir in splits.items():
        if not src_dir.exists():
            print(f"[WARN] {src_dir} కనిపించలేదు, skip చేస్తున్నాం")
            continue

        image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        images = [f for f in src_dir.iterdir() if f.suffix.lower() in image_extensions]

        if not images:
            print(f"[WARN] {src_dir} లో images లేవు")
            continue

        random.shuffle(images)
        val_count   = max(1, int(len(images) * val_ratio))
        train_count = len(images) - val_count

        val_images   = images[:val_count]
        train_images = images[val_count:]

        # Train copy
        train_dst = Path(f"dataset/train/{gender}")
        train_dst.mkdir(parents=True, exist_ok=True)
        for img in train_images:
            shutil.copy2(str(img), str(train_dst / img.name))

        # Val copy
        val_dst = Path(f"dataset/val/{gender}")
        val_dst.mkdir(parents=True, exist_ok=True)
        for img in val_images:
            shutil.copy2(str(img), str(val_dst / img.name))

        print(f"  {gender.capitalize():8} → Train: {train_count:4d} | Val: {val_count:4d}")
        total_train += train_count
        total_val   += val_count

    print(f"\n{'='*40}")
    print(f"[DONE] Dataset Ready!")
    print(f"  Total Train : {total_train}")
    print(f"  Total Val   : {total_val}")
    print(f"  Structure   : dataset/train/{{male,female}}/")
    print(f"                dataset/val/{{male,female}}/")
    print(f"{'='*40}")
    print(f"\n[NEXT STEP] Model train చేయి:")
    print(f"  python train_model.py")


# ─────────────────────────────────────────────
# Mode 3: UTKFace Public Dataset Import
# ─────────────────────────────────────────────

def import_utkface(utkface_dir: str, val_ratio: float = 0.2):
    """
    UTKFace dataset నుండి images organize చేయడం.

    UTKFace filename format: [age]_[gender]_[race]_[date].jpg
        gender: 0 = Male, 1 = Female

    Download: https://susanqq.github.io/UTKFace/
    """
    utkface_dir = Path(utkface_dir)

    if not utkface_dir.exists():
        print(f"[ERROR] UTKFace folder కనిపించలేదు: {utkface_dir}")
        print("[INFO] Download link: https://susanqq.github.io/UTKFace/")
        return

    image_extensions = {".jpg", ".jpeg", ".png", ".chip.jpg"}
    images = [f for f in utkface_dir.iterdir() 
              if f.name.endswith('.jpg') or f.name.endswith('.png')]

    print(f"\n[INFO] UTKFace: {len(images)} images కనిపించాయి")
    print("[INFO] Organizing...")

    male_images   = []
    female_images = []
    skipped       = 0

    for img_path in images:
        parts = img_path.stem.split("_")
        if len(parts) < 2:
            skipped += 1
            continue

        try:
            age    = int(parts[0])
            gender = int(parts[1])  # 0=Male, 1=Female
        except ValueError:
            skipped += 1
            continue

        # Age range filter (very young/old faces might confuse model)
        if age < 5 or age > 90:
            skipped += 1
            continue

        if gender == 0:
            male_images.append(img_path)
        elif gender == 1:
            female_images.append(img_path)
        else:
            skipped += 1

    print(f"  Male   : {len(male_images)}")
    print(f"  Female : {len(female_images)}")
    print(f"  Skipped: {skipped}")

    # Copy to faces/ folder తో split చేయడం
    random.seed(42)

    for gender_label, img_list in [("male", male_images), ("female", female_images)]:
        random.shuffle(img_list)
        val_count   = max(1, int(len(img_list) * val_ratio))
        train_imgs  = img_list[val_count:]
        val_imgs    = img_list[:val_count]

        for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
            dst = Path(f"dataset/{split}/{gender_label}")
            dst.mkdir(parents=True, exist_ok=True)
            for img in imgs:
                shutil.copy2(str(img), str(dst / img.name))

        print(f"  {gender_label.capitalize():8} → Train: {len(train_imgs):5d} | Val: {val_count:4d}")

    print(f"\n[DONE] UTKFace Dataset Organized!")
    print(f"[NEXT STEP] python train_model.py")


# ─────────────────────────────────────────────
# Dataset Stats Checker
# ─────────────────────────────────────────────

def check_dataset_stats():
    """Dataset లో ఎన్ని images ఉన్నాయో చూపిస్తుంది."""
    print("\n[INFO] Dataset Statistics:")
    print(f"{'─'*40}")

    base = Path("dataset")
    if not base.exists():
        print("[WARN] dataset/ folder కనిపించలేదు")
        return

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    total = 0

    for split in ["train", "val"]:
        split_dir = base / split
        if not split_dir.exists():
            continue

        print(f"\n  {split.upper()}:")
        for gender_dir in sorted(split_dir.iterdir()):
            if gender_dir.is_dir():
                count = len([f for f in gender_dir.iterdir()
                             if f.suffix.lower() in image_extensions])
                print(f"    {gender_dir.name:10} : {count:5d} images")
                total += count

    print(f"\n  {'─'*30}")
    print(f"  Total            : {total:5d} images")
    print(f"{'─'*40}\n")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Faces ని Male/Female గా Organize చేయడం"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["interactive", "auto_split", "utkface", "stats"],
        required=True,
        help=(
            "interactive  : Manual labeling (faces/unknown చూసి label చేయడం)\n"
            "auto_split   : faces/male + faces/female → dataset/ కి split\n"
            "utkface      : UTKFace public dataset import\n"
            "stats        : Dataset statistics చూపించడం"
        )
    )
    parser.add_argument(
        "--input",
        type=str,
        default="faces/unknown",
        help="Input faces folder (interactive/utkface mode కోసం)"
    )
    parser.add_argument(
        "--male_dir",
        type=str,
        default="faces/male",
        help="Male faces folder (auto_split mode కోసం)"
    )
    parser.add_argument(
        "--female_dir",
        type=str,
        default="faces/female",
        help="Female faces folder (auto_split mode కోసం)"
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Validation set ratio (default: 0.2 = 20%%)"
    )

    args = parser.parse_args()

    if args.mode == "interactive":
        interactive_labeling(args.input)

    elif args.mode == "auto_split":
        auto_split(args.male_dir, args.female_dir, args.val_ratio)

    elif args.mode == "utkface":
        import_utkface(args.input, args.val_ratio)

    elif args.mode == "stats":
        check_dataset_stats()


if __name__ == "__main__":
    main()
