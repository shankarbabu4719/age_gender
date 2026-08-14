"""
crop_dataset_faces.py
---------------------
InsightFace తో dataset లో ఉన్న images నుండి face crop చేసి
same location లో replace చేయడం.

- Face detect అయితే  → largest face crop చేసి save చేయడం
- Face detect కాకపోతే → image delete చేయడం

Usage:
    python crop_dataset_faces.py --dataset dataset/gender_dataset
    python crop_dataset_faces.py --dataset dataset/age_dataset
"""

import os
import argparse
import cv2
import numpy as np
from insightface.app import FaceAnalysis

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def load_detector():
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def crop_largest_face(img_bgr, faces):
    """Largest face (biggest bbox area) crop చేయడం."""
    largest = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
    x1, y1, x2, y2 = largest.bbox.astype(int)
    h, w = img_bgr.shape[:2]
    x1 = max(0, x1);  y1 = max(0, y1)
    x2 = min(w, x2);  y2 = min(h, y2)
    crop = img_bgr[y1:y2, x1:x2]
    return crop


def process_folder(app, folder, stats):
    files = [f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)]
    for fname in files:
        path = os.path.join(folder, fname)
        img  = cv2.imread(path)
        if img is None:
            os.remove(path)
            stats["unreadable"] += 1
            continue

        faces = app.get(img)
        if len(faces) == 0:
            os.remove(path)
            stats["no_face"] += 1
            continue

        crop = crop_largest_face(img, faces)
        if crop.size == 0:
            os.remove(path)
            stats["no_face"] += 1
            continue

        cv2.imwrite(path, crop)
        stats["cropped"] += 1


def main(dataset_root):
    print(f"Dataset : {dataset_root}")
    print("Loading InsightFace...")
    app = load_detector()
    print("InsightFace Loaded\n")

    stats = {"cropped": 0, "no_face": 0, "unreadable": 0}

    # Walk all subfolders (train/val/class)
    for root, dirs, files in os.walk(dataset_root):
        # Skip root itself, process only leaf folders with images
        img_files = [f for f in files if f.lower().endswith(IMG_EXTS)]
        if not img_files:
            continue

        rel = os.path.relpath(root, dataset_root)
        print(f"Processing: {rel}  ({len(img_files)} images)")
        process_folder(app, root, stats)
        print(f"  → cropped={stats['cropped']}  no_face={stats['no_face']}  "
              f"unreadable={stats['unreadable']}")

    print(f"\n{'='*50}")
    print(f"Total cropped    : {stats['cropped']}")
    print(f"No face (deleted): {stats['no_face']}")
    print(f"Unreadable       : {stats['unreadable']}")
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Dataset root folder")
    args = parser.parse_args()
    main(args.dataset)
