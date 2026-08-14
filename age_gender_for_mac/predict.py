"""
Age + Gender Prediction using CoreML models
=============================================
Age    : weights/age_model.mlpackage    (ResNet18 CoreML)
Gender : weights/gender_model.mlpackage (EfficientNet CoreML)
Face   : InsightFace buffalo_l (ONNX detection)

Usage:
  python predict.py --input /path/to/image.jpg
  python predict.py --input /path/to/folder --output /path/to/save
"""

import os
import sys
import argparse

import cv2
import numpy as np
import coremltools as ct
import torch.nn.functional as F
import torch
from PIL import Image
from insightface.app import FaceAnalysis


# =====================================
# CONFIG
# =====================================

WEIGHTS_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
AGE_CLASSES    = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60+"]
GENDER_CLASSES = ["Male", "Female"]


# =====================================
# LOAD MODELS
# =====================================

print("Loading CoreML Age Model...")
age_model = ct.models.MLModel(f"{WEIGHTS_DIR}/age_model.mlpackage")
print("Age Model Loaded")

print("Loading CoreML Gender Model...")
gender_model = ct.models.MLModel(f"{WEIGHTS_DIR}/gender_model.mlpackage")
print("Gender Model Loaded")

print("Loading InsightFace...")
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=-1, det_size=(640, 640))
print("InsightFace Loaded")


# =====================================
# PREPROCESS
# =====================================

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(face_bgr, size=224):
    """BGR numpy → normalized float32 tensor (1,3,H,W)"""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, (size, size))
    img      = face_rgb.astype(np.float32) / 255.0
    img      = (img - MEAN) / STD                     # ImageNet normalize
    img      = img.transpose(2, 0, 1)                 # HWC → CHW
    img      = np.expand_dims(img, axis=0)             # → (1,3,H,W)
    return img


# =====================================
# PREDICT
# =====================================

def predict_age(tensor):
    out    = age_model.predict({"input_image": tensor})
    logits = list(out.values())[0]
    logits = np.array(logits).flatten()
    probs  = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    idx    = int(np.argmax(probs))
    return AGE_CLASSES[idx], float(probs[idx]) * 100


def predict_gender(tensor):
    out    = gender_model.predict({"input_image": tensor})
    logits = list(out.values())[0]
    logits = np.array(logits).flatten()
    probs  = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    idx    = int(np.argmax(probs))
    return GENDER_CLASSES[idx], float(probs[idx]) * 100


# =====================================
# PROCESS SINGLE IMAGE
# =====================================

def process_image(img_path, output_dir):
    img = cv2.imread(img_path)
    if img is None:
        print(f"  [SKIP] Cannot read: {os.path.basename(img_path)}")
        return

    h, w = img.shape[:2]
    if max(h, w) > 1920:
        scale = 1920 / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)))
        h, w  = img.shape[:2]

    faces = app.get(img)

    if len(faces) == 0:
        print(f"  No Face Found")
        return

    output = img.copy()

    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face.bbox.astype(int)
        x1 = max(0, x1);  y1 = max(0, y1)
        x2 = min(w, x2);  y2 = min(h, y2)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        tensor = preprocess(crop)

        age_label, age_conf       = predict_age(tensor)
        gender_label, gender_conf = predict_gender(tensor)

        print(f"  Face {i+1}: Age={age_label} ({age_conf:.1f}%)  "
              f"Gender={gender_label} ({gender_conf:.1f}%)")

        # Draw
        color = (0, 255, 0)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        text  = f"{age_label} | {gender_label} ({gender_conf:.0f}%)"
        font  = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thick = 2

        (tw, th), bl = cv2.getTextSize(text, font, scale, thick)

        if y1 - th - bl - 6 >= 0:
            bg_y1  = y1 - th - bl - 6
            bg_y2  = y1
            text_y = y1 - bl - 2
        else:
            bg_y1  = y1
            bg_y2  = y1 + th + bl + 6
            text_y = y1 + th + 2

        bg_x2 = min(x1 + tw + 4, w)
        cv2.rectangle(output, (x1, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.putText(output, text, (x1 + 2, text_y), font, scale, (0, 0, 0), thick)

    save_path = os.path.join(output_dir, os.path.basename(img_path))
    cv2.imwrite(save_path, output)


# =====================================
# MAIN
# =====================================

def main(input_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    if os.path.isfile(input_path):
        print(f"\nSingle image: {input_path}")
        print("=" * 50)
        process_image(input_path, output_dir)
        print("=" * 50)
        print(f"Done! Saved → {output_dir}")

    elif os.path.isdir(input_path):
        valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
        images    = sorted([f for f in os.listdir(input_path)
                            if f.lower().endswith(valid_ext)])

        if not images:
            print(f"No images found in: {input_path}")
            sys.exit(1)

        print(f"\nTotal images: {len(images)}")
        print("=" * 50)

        for idx, fname in enumerate(images, 1):
            print(f"[{idx:02d}/{len(images)}] {fname}")
            process_image(os.path.join(input_path, fname), output_dir)

        print("=" * 50)
        print(f"Done! Outputs saved → {output_dir}")
    else:
        print(f"[ERROR] Path not found: {input_path}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CoreML Age + Gender Prediction")
    parser.add_argument("--input",  required=True,  help="Image file or folder")
    parser.add_argument("--output", default="outputs", help="Output folder")
    args = parser.parse_args()
    main(args.input, args.output)
