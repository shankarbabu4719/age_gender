"""
Age + Gender Prediction Pipeline
==================================
Age    : weights/age_model.pth    (EfficientNet-B0 — 7 classes)
Gender : weights/gender_model.pth (EfficientNet-B0 — 98.1% accuracy)
Face   : InsightFace buffalo_l (face crop tho predict)

Usage:
  python predict.py --input /path/to/image.jpg
  python predict.py --input /path/to/folder --output outputs/results
"""

import os
import sys
import argparse

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import efficientnet_b0
from PIL import Image
from insightface.app import FaceAnalysis


# =====================================
# CONFIG
# =====================================

WEIGHTS_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "new_weights")
AGE_MODEL_PATH = os.path.join(WEIGHTS_DIR, "age_model.pth")
GEN_MODEL_PATH = os.path.join(WEIGHTS_DIR, "gender_model.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================
# TRANSFORM
# =====================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# =====================================
# LOAD MODELS
# =====================================

def load_models():
    # Age model — EfficientNet-B0
    print("Loading Age Model    : age_model.pth (EfficientNet-B0)")
    age_ckpt    = torch.load(AGE_MODEL_PATH, map_location=DEVICE, weights_only=False)
    age_classes = age_ckpt["classes"]
    num_classes = age_ckpt.get("num_classes", len(age_classes))
    age_model   = efficientnet_b0(weights=None)
    age_model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(age_model.classifier[1].in_features, num_classes)
    )
    age_model.load_state_dict(age_ckpt["model_state_dict"])
    age_model.to(DEVICE).eval()

    # Gender model — EfficientNet-B0
    print("Loading Gender Model : gender_model.pth (EfficientNet-B0, 98.1%)")
    gen_ckpt    = torch.load(GEN_MODEL_PATH, map_location=DEVICE, weights_only=False)
    gen_classes = gen_ckpt["classes"]
    gen_model   = efficientnet_b0(weights=None)
    gen_model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(gen_model.classifier[1].in_features, len(gen_classes))
    )
    gen_model.load_state_dict(gen_ckpt["model"])
    gen_model.to(DEVICE).eval()

    print(f"Age classes    : {age_classes}")
    print(f"Gender classes : {gen_classes}")
    print(f"Device         : {DEVICE}\n")

    return age_model, age_classes, gen_model, gen_classes


# =====================================
# PREDICT — face crop tho
# =====================================

def predict(age_model, age_classes, gen_model, gen_classes, crop_bgr):
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    t   = transform(pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        age_prob = torch.softmax(age_model(t), dim=1)
        age_c, age_p = torch.max(age_prob, dim=1)
        age_label = age_classes[age_p.item()]
        age_conf  = age_c.item() * 100

        gen_prob = F.softmax(gen_model(t), dim=1)
        gen_c, gen_p = torch.max(gen_prob, dim=1)
        gen_label = gen_classes[gen_p.item()]
        gen_conf  = gen_c.item() * 100

    return age_label, age_conf, gen_label, gen_conf


# =====================================
# DRAW — age + gender single box
# =====================================

def draw_result(img, x1, y1, x2, y2, age_label, age_conf, gen_label, gen_conf, w):
    color = (0, 255, 0)
    font  = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.60
    thick = 2

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    line1 = f"Age: {age_label} ({age_conf:.0f}%)"
    line2 = f"Gender: {gen_label} ({gen_conf:.0f}%)"

    (tw1, th1), bl1 = cv2.getTextSize(line1, font, scale, thick)
    (tw2, th2), bl2 = cv2.getTextSize(line2, font, scale, thick)

    box_h = th1 + th2 + bl1 + 10
    box_w = max(tw1, tw2) + 8

    if y1 - box_h - 4 >= 0:
        bg_y1 = y1 - box_h - 4
        bg_y2 = y1
        t1_y  = bg_y1 + th1 + 2
        t2_y  = t1_y + th2 + bl1 + 2
    else:
        bg_y1 = y2
        bg_y2 = y2 + box_h + 4
        t1_y  = bg_y1 + th1 + 2
        t2_y  = t1_y + th2 + bl1 + 2

    bx2 = min(x1 + box_w, w)
    cv2.rectangle(img, (x1, bg_y1), (bx2, bg_y2), color, -1)
    cv2.putText(img, line1, (x1 + 4, t1_y), font, scale, (0, 0, 0), thick)
    cv2.putText(img, line2, (x1 + 4, t2_y), font, scale, (0, 0, 0), thick)

    return img


# =====================================
# PROCESS SINGLE IMAGE
# =====================================

def process_image(age_model, age_classes, gen_model, gen_classes,
                  app, img_path, output_dir):

    img = cv2.imread(img_path)
    if img is None:
        print(f"  [SKIP] Cannot read: {os.path.basename(img_path)}")
        return

    h, w = img.shape[:2]
    if max(h, w) > 1920:
        s   = 1920 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        h, w = img.shape[:2]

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

        age_label, age_conf, gen_label, gen_conf = predict(
            age_model, age_classes, gen_model, gen_classes, crop
        )

        print(f"  Face {i+1}: Age={age_label} ({age_conf:.0f}%)  "
              f"Gender={gen_label} ({gen_conf:.0f}%)")

        output = draw_result(output, x1, y1, x2, y2,
                             age_label, age_conf, gen_label, gen_conf, w)

    fname = os.path.basename(img_path)
    cv2.imwrite(os.path.join(output_dir, fname), output)


# =====================================
# MAIN
# =====================================

def main(input_path, output_dir):
    # output_dir లేకపోతే input folder name తో outputs/ లో save చేయాలి
    if output_dir is None:
        folder_name = os.path.basename(os.path.abspath(input_path).rstrip("/"))
        output_dir  = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "outputs", folder_name
        )

    os.makedirs(output_dir, exist_ok=True)

    age_model, age_classes, gen_model, gen_classes = load_models()

    print("Loading InsightFace...")
    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=-1, det_size=(640, 640))
    print("InsightFace Loaded\n")

    if os.path.isfile(input_path):
        print(f"Single image: {input_path}")
        print("=" * 55)
        process_image(age_model, age_classes, gen_model, gen_classes,
                      app, input_path, output_dir)
        print("=" * 55)
        print(f"Done! Saved → {output_dir}")

    elif os.path.isdir(input_path):
        valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
        images    = sorted([f for f in os.listdir(input_path)
                            if f.lower().endswith(valid_ext)])
        if not images:
            print(f"No images found in: {input_path}")
            sys.exit(1)

        print(f"Total images: {len(images)}")
        print("=" * 55)

        for idx, fname in enumerate(images, 1):
            print(f"[{idx:02d}/{len(images)}] {fname}")
            process_image(age_model, age_classes, gen_model, gen_classes,
                          app, os.path.join(input_path, fname), output_dir)

        print("=" * 55)
        print(f"Done! Outputs saved → {output_dir}")
    else:
        print(f"[ERROR] Path not found: {input_path}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Age + Gender Prediction")
    parser.add_argument("--input",  required=True,           help="Image file or folder")
    parser.add_argument("--output", default=None,            help="Output folder (optional, default: outputs/<input_name>)")
    args = parser.parse_args()
    main(args.input, args.output)
