"""
detect_and_crop.py
------------------
Extracted frames నుండి faces detect చేసి crop చేస్తుంది.
RetinaFace వాడి high accuracy తో faces తీస్తుంది.

Usage:
    python detect_and_crop.py --input frames/ --output faces/unknown/
    python detect_and_crop.py --input frames/ --output faces/unknown/ --min_size 60 --padding 20
"""

import cv2
import os
import argparse
import numpy as np
from pathlib import Path

# InsightFace detector setup
try:
    import insightface
    from insightface.app import FaceAnalysis
    _app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
    _app.prepare(ctx_id=0, det_size=(640, 640))
    DETECTOR = "insightface"
    print("[INFO] InsightFace detector loaded")
except Exception:
    DETECTOR = "opencv"
    print("[WARN] InsightFace load కాలేదు, OpenCV వాడుతున్నాం")


# ─────────────────────────────────────────────
# Face Detection Functions
# ─────────────────────────────────────────────

def detect_faces_insightface(image: np.ndarray):
    """
    InsightFace తో faces detect చేయడం.
    Returns: list of [x1, y1, x2, y2] bounding boxes
    """
    try:
        faces = _app.get(image)
        boxes = []
        for face in faces:
            box = face.bbox.astype(int).tolist()  # [x1, y1, x2, y2]
            if face.det_score > 0.5:
                boxes.append(box)
        return boxes
    except Exception as e:
        print(f"[WARN] InsightFace error: {e}")
        return []


def detect_faces_opencv(image: np.ndarray):
    """
    OpenCV Haar Cascade తో faces detect చేయడం (fallback).
    Returns: list of (x1, y1, x2, y2) bounding boxes
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    boxes = []
    for (x, y, w, h) in faces:
        boxes.append([x, y, x + w, y + h])
    return boxes


def detect_faces(image: np.ndarray):
    """Detector select చేసి faces return చేయడం."""
    if DETECTOR == "insightface":
        return detect_faces_insightface(image)
    else:
        return detect_faces_opencv(image)


# ─────────────────────────────────────────────
# Face Crop Function
# ─────────────────────────────────────────────

def crop_face(image: np.ndarray, box: list, padding: int = 20, target_size: int = 224):
    """
    Detected face bounding box నుండి face crop చేస్తుంది.

    Args:
        image       : Full frame image
        box         : [x1, y1, x2, y2]
        padding     : Face చుట్టూ extra pixels (expressions capture కోసం)
        target_size : Output face image size (224x224 — model input కోసం)
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box

    # Padding add చేయడం (image boundary దాటకుండా)
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    face_crop = image[y1:y2, x1:x2]

    if face_crop.size == 0:
        return None

    # Resize to target size
    face_resized = cv2.resize(face_crop, (target_size, target_size))
    return face_resized


# ─────────────────────────────────────────────
# Main Processing
# ─────────────────────────────────────────────

def process_frames(
    input_dir: str,
    output_dir: str,
    min_face_size: int = 60,
    padding: int = 20,
    target_size: int = 224
):
    """
    Frames folder లో ఉన్న అన్ని images process చేసి faces save చేస్తుంది.

    Args:
        input_dir     : Frames ఉన్న folder (extract_frames.py output)
        output_dir    : Cropped faces save చేయాల్సిన folder
        min_face_size : ఇంత కంటే చిన్న faces skip చేయడం (pixels)
        padding       : Face చుట్టూ extra space
        target_size   : Save చేసే face image size
    """
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Supported image formats
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Input dir లో అన్ని images తీయడం (subdirectories తో సహా)
    image_files = [
        f for f in input_dir.rglob("*")
        if f.suffix.lower() in image_extensions
    ]

    if not image_files:
        print(f"[ERROR] {input_dir} లో images కనిపించలేదు!")
        return

    print(f"\n[INFO] మొత్తం {len(image_files)} frames process చేస్తున్నాం")
    print(f"[INFO] Detector: {DETECTOR.upper()}")
    print(f"[INFO] Min face size: {min_face_size}px, Padding: {padding}px")
    print(f"[INFO] Output: {output_dir}\n")

    total_faces  = 0
    total_images = 0
    skipped      = 0

    for idx, img_path in enumerate(image_files):
        image = cv2.imread(str(img_path))
        if image is None:
            skipped += 1
            continue

        # Face detection
        boxes = detect_faces(image)

        if not boxes:
            continue

        total_images += 1

        for face_idx, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            face_w = x2 - x1
            face_h = y2 - y1

            # చాలా చిన్న faces skip చేయడం
            if face_w < min_face_size or face_h < min_face_size:
                continue

            face_img = crop_face(image, box, padding, target_size)
            if face_img is None:
                continue

            # Unique filename: original_image_name + face_index
            base_name  = img_path.stem
            face_fname = f"{base_name}_face{face_idx:02d}.jpg"
            save_path  = output_dir / face_fname

            cv2.imwrite(str(save_path), face_img)
            total_faces += 1

        # Progress
        if (idx + 1) % 100 == 0:
            print(f"[INFO] {idx + 1}/{len(image_files)} frames processed | {total_faces} faces saved...")

    print(f"\n{'='*50}")
    print(f"[DONE] Processing Complete!")
    print(f"  Frames processed : {total_images}")
    print(f"  Faces saved      : {total_faces}")
    print(f"  Skipped          : {skipped}")
    print(f"  Output folder    : {output_dir}")
    print(f"{'='*50}")
    print(f"\n[NEXT STEP] ఇప్పుడు faces చూసి male/female గా organize చేయి:")
    print(f"  python organize_dataset.py --faces_dir {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Frames నుండి Faces Detect చేసి Crop చేయడం"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="frames",
        help="Frames ఉన్న folder (default: frames/)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="faces/unknown",
        help="Cropped faces save folder (default: faces/unknown/)"
    )
    parser.add_argument(
        "--min_size",
        type=int,
        default=60,
        help="Minimum face size in pixels (default: 60)"
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=20,
        help="Face చుట్టూ extra padding pixels (default: 20)"
    )
    parser.add_argument(
        "--target_size",
        type=int,
        default=224,
        help="Output face image size (default: 224)"
    )

    args = parser.parse_args()

    process_frames(
        input_dir    = args.input,
        output_dir   = args.output,
        min_face_size= args.min_size,
        padding      = args.padding,
        target_size  = args.target_size
    )


if __name__ == "__main__":
    main()
