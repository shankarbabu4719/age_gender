"""
Face Crop Script
=================
Input  : Raw images in Male/ and Female/ folders
Output : Face crops saved to dataset/train/ and dataset/val/

Flow:
  raw_data/Male/   → InsightFace detect → crop → dataset/train/Male/ + dataset/val/Male/
  raw_data/Female/ → InsightFace detect → crop → dataset/train/Female/ + dataset/val/Female/

Split : 80% train, 20% val (automatic)

Usage:
  python crop_faces.py --input /path/to/raw_data
  python crop_faces.py --input /path/to/raw_data --split 0.8
"""

import os
import sys
import argparse
import random
import cv2
from insightface.app import FaceAnalysis

# =====================================
# CONFIG
# =====================================

CLASSES    = ["Male", "Female"]

# Folder name mapping — handles different cases
CLASS_FOLDER_MAP = {
    "Male":   ["Male", "MALE", "male"],
    "Female": ["Female", "FEMALE", "female"]
}
TRAIN_SPLIT = 0.9   # 90% train, 10% val
PADDING     = 0.2   # extra padding around face crop
MIN_FACE_SIZE = 40  # minimum face size in pixels


# =====================================
# SETUP
# =====================================

def setup_output_dirs():
    for split in ["train", "val"]:
        for cls in CLASSES:
            os.makedirs(f"dataset/{split}/{cls}", exist_ok=True)
    print("Output dirs ready:")
    print("  dataset/train/Male/   dataset/train/Female/")
    print("  dataset/val/Male/     dataset/val/Female/")


# =====================================
# CROP FACES
# =====================================

def crop_face_with_padding(img, bbox, padding=0.2):
    """Crop face with extra padding around bbox."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox.astype(int)

    # Add padding
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(bw * padding)
    pad_y = int(bh * padding)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    return img[y1:y2, x1:x2]


# =====================================
# PROCESS CLASS
# =====================================

def process_class(app, input_dir, class_name, train_split):
    """Process all images in a class folder."""

    valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
    images    = sorted([f for f in os.listdir(input_dir)
                        if f.lower().endswith(valid_ext)])

    if len(images) == 0:
        print(f"  [WARN] No images found in: {input_dir}")
        return 0, 0

    # Shuffle and split
    random.shuffle(images)
    split_idx   = int(len(images) * train_split)
    train_files = images[:split_idx]
    val_files   = images[split_idx:]

    print(f"\n  {class_name}: {len(images)} images → "
          f"train={len(train_files)}, val={len(val_files)}")

    train_count = 0
    val_count   = 0
    skip_count  = 0

    for split, files, count_ref in [
        ("train", train_files, None),
        ("val",   val_files,   None)
    ]:
        saved = 0
        for fname in files:
            img_path = os.path.join(input_dir, fname)
            img      = cv2.imread(img_path)

            if img is None:
                skip_count += 1
                continue

            # Resize if too large
            h, w = img.shape[:2]
            if max(h, w) > 1920:
                scale = 1920 / max(h, w)
                img   = cv2.resize(img, (int(w * scale), int(h * scale)))

            try:
                faces = app.get(img)
            except Exception:
                skip_count += 1
                continue

            if len(faces) == 0:
                skip_count += 1
                continue

            # Use largest face
            face = max(faces,
                       key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))

            # Skip small faces
            fw = face.bbox[2] - face.bbox[0]
            fh = face.bbox[3] - face.bbox[1]
            if fw < MIN_FACE_SIZE or fh < MIN_FACE_SIZE:
                skip_count += 1
                continue

            crop = crop_face_with_padding(img, face.bbox, PADDING)
            if crop.size == 0:
                skip_count += 1
                continue

            # Save crop
            base     = os.path.splitext(fname)[0]
            out_name = f"{base}_face.jpg"
            out_path = os.path.join(f"dataset/{split}/{class_name}", out_name)
            cv2.imwrite(out_path, crop)
            saved += 1

        if split == "train":
            train_count = saved
        else:
            val_count = saved

    print(f"    Saved → train={train_count}, val={val_count}  "
          f"(skipped={skip_count} — no face/small/blur)")

    return train_count, val_count


# =====================================
# MAIN
# =====================================

def main(input_dir, train_split):

    # Validate input — check all possible folder name variants
    for cls in CLASSES:
        found = False
        for variant in CLASS_FOLDER_MAP[cls]:
            if os.path.isdir(os.path.join(input_dir, variant)):
                found = True
                break
        if not found:
            print(f"[ERROR] Folder not found for class '{cls}' in: {input_dir}")
            print(f"  Expected one of: {CLASS_FOLDER_MAP[cls]}")
            sys.exit(1)

    setup_output_dirs()

    # Load InsightFace
    print("\nLoading InsightFace...")
    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=-1, det_size=(640, 640))
    print("InsightFace loaded")

    # Process each class
    total_train = 0
    total_val   = 0

    for cls in CLASSES:
        # Find actual folder name
        cls_dir = None
        for variant in CLASS_FOLDER_MAP[cls]:
            candidate = os.path.join(input_dir, variant)
            if os.path.isdir(candidate):
                cls_dir = candidate
                break
        t, v = process_class(app, cls_dir, cls, train_split)
        total_train += t
        total_val   += v

    print("\n" + "=" * 50)
    print(f"Done!")
    print(f"  Total train crops : {total_train}")
    print(f"  Total val crops   : {total_val}")
    print(f"\nNow run training:")
    print(f"  python train.py")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop faces for gender training")
    parser.add_argument(
        "--input",
        required=True,
        help="Folder with Male/ and Female/ subfolders containing raw images"
    )
    parser.add_argument(
        "--split",
        type=float,
        default=TRAIN_SPLIT,
        help="Train split ratio (default: 0.8)"
    )
    args = parser.parse_args()

    random.seed(42)
    main(args.input, args.split)
