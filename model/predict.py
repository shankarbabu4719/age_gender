"""
predict.py
----------
Trained model వాడి ఒక్క image లేదా folder లో ఉన్న
అన్ని images కి Gender + Age predict చేస్తుంది.

Usage:
    # Single image
    python predict.py --image photo.jpg

    # Folder లో అన్ని images
    python predict.py --folder output/

    # Webcam real-time
    python predict.py --webcam

    # Custom model path
    python predict.py --image photo.jpg --model models/best_model.pth

    # Result image save చేయడం
    python predict.py --image photo.jpg --save output/result.jpg
"""

import cv2
import torch
import argparse
import numpy as np
from pathlib import Path
from torchvision import transforms
from PIL import Image

# train_model.py నుండి model import చేయడం
from train_model import GenderAgeModel


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
IMAGE_SIZE = 224
GENDER_MAP = {0: "Male", 1: "Female"}
GENDER_COLOR = {
    "Male":   (255, 100, 50),   # Blue-ish (BGR)
    "Female": (50, 100, 255),   # Red-ish  (BGR)
}


# ─────────────────────────────────────────────
# Transform (Inference)
# ─────────────────────────────────────────────

INFER_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std= [0.229, 0.224, 0.225]
    ),
])


# ─────────────────────────────────────────────
# Model Loader
# ─────────────────────────────────────────────

def load_model(model_path: str = "models/best_model.pth") -> GenderAgeModel:
    """Trained model load చేయడం."""
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model కనిపించలేదు: {model_path}\n"
            f"ముందు train చేయి: python train_model.py"
        )

    model = GenderAgeModel(pretrained=False).to(DEVICE)
    model.load_state_dict(
        torch.load(str(model_path), map_location=DEVICE)
    )
    model.eval()
    print(f"[INFO] Model loaded: {model_path} (device: {DEVICE})")
    return model


# ─────────────────────────────────────────────
# Face Detector
# ─────────────────────────────────────────────

def get_face_boxes(image_bgr: np.ndarray) -> list:
    """
    Image లో faces detect చేయడం.
    InsightFace available ఉంటే వాడుతుంది, లేకపోతే OpenCV.
    Returns: list of [x1, y1, x2, y2]
    """
    try:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        faces = app.get(image_bgr)
        boxes = []
        for face in faces:
            if face.det_score > 0.5:
                boxes.append(face.bbox.astype(int).tolist())
        return boxes
    except Exception:
        pass

    # Fallback → OpenCV
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    return [[x, y, x+w, y+h] for (x, y, w, h) in faces]


# ─────────────────────────────────────────────
# Core Prediction
# ─────────────────────────────────────────────

def predict_face(model: GenderAgeModel, face_bgr: np.ndarray) -> dict:
    """
    ఒక్క face crop ని model కి pass చేసి result తీయడం.

    Returns:
        {
            "gender"      : "Male" or "Female",
            "gender_conf" : 0.0 – 1.0  (confidence),
            "age"         : int (estimated age),
        }
    """
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_img  = Image.fromarray(face_rgb)
    tensor   = INFER_TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)  # [1, C, H, W]

    with torch.no_grad():
        gender_logits, age_norm = model(tensor)

    # Gender
    probs        = torch.softmax(gender_logits, dim=1)[0]
    gender_idx   = int(torch.argmax(probs).item())
    gender_conf  = float(probs[gender_idx].item())
    gender_label = GENDER_MAP[gender_idx]

    # Age (0–1 → 0–100)
    age = int(round(float(age_norm.item()) * 100))
    age = max(1, min(99, age))   # clamp

    return {
        "gender":      gender_label,
        "gender_conf": gender_conf,
        "age":         age,
    }


def predict_image(
    model: GenderAgeModel,
    image_path: str,
    save_path: str = None,
    show: bool = True
) -> list:
    """
    ఒక image లో ఉన్న అన్ని faces predict చేస్తుంది.
    Result image లో bounding box + label draw చేస్తుంది.

    Returns: list of prediction dicts
    """
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"[ERROR] Image కనిపించలేదు: {image_path}")
        return []

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[ERROR] Image read చేయలేకపోయాం: {image_path}")
        return []

    results = _process_frame(model, image)

    print(f"\n[IMAGE] {image_path.name}")
    _print_results(results)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), image)
        print(f"[SAVED] Result image → {save_path}")

    if show:
        cv2.imshow(f"Result — {image_path.name}", image)
        print("[INFO] ఏదైనా key press చేయి window close అవుతుంది")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return results


def _process_frame(model: GenderAgeModel, frame: np.ndarray) -> list:
    """
    ఒక frame లో faces detect చేసి predict చేసి
    frame మీద annotations draw చేస్తుంది.
    """
    h, w = frame.shape[:2]
    boxes   = get_face_boxes(frame)
    results = []

    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box]

        # Boundary check
        x1 = max(0, x1 - 10)
        y1 = max(0, y1 - 10)
        x2 = min(w, x2 + 10)
        y2 = min(h, y2 + 10)

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        pred = predict_face(model, face_crop)
        pred["box"] = [x1, y1, x2, y2]
        results.append(pred)

        # ── Draw on frame ──────────────────────
        color = GENDER_COLOR[pred["gender"]]
        label = f"{pred['gender']} | Age: {pred['age']}"
        conf  = f"{pred['gender_conf']*100:.1f}%"

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        label_y = y1 - 10 if y1 > 30 else y2 + 25
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (x1, label_y - lh - 6), (x1 + lw + 4, label_y + 4), color, -1)

        # Text
        cv2.putText(frame, label, (x1 + 2, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Confidence (small)
        cv2.putText(frame, conf, (x2 - 55, y2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    return results


def _print_results(results: list):
    if not results:
        print("  [WARN] Faces కనిపించలేదు!")
        return
    print(f"  Faces found: {len(results)}")
    for i, r in enumerate(results, 1):
        print(f"  Face {i}: {r['gender']} ({r['gender_conf']*100:.1f}%) | Age: ~{r['age']} years")


# ─────────────────────────────────────────────
# Folder Batch Prediction
# ─────────────────────────────────────────────

def predict_folder(model: GenderAgeModel, folder: str, save_dir: str = None):
    """Folder లో ఉన్న అన్ని images predict చేయడం."""
    folder = Path(folder)
    exts   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [f for f in folder.iterdir() if f.suffix.lower() in exts]

    if not images:
        print(f"[ERROR] {folder} లో images కనిపించలేదు!")
        return

    print(f"\n[INFO] {len(images)} images processing...\n")

    all_results = []
    for img_path in images:
        save_path = None
        if save_dir:
            save_path = str(Path(save_dir) / f"result_{img_path.name}")

        results = predict_image(model, str(img_path), save_path=save_path, show=False)
        all_results.extend(results)

    # Summary
    males   = sum(1 for r in all_results if r["gender"] == "Male")
    females = sum(1 for r in all_results if r["gender"] == "Female")
    ages    = [r["age"] for r in all_results]

    print(f"\n{'='*50}")
    print(f"[SUMMARY]")
    print(f"  Total Faces : {len(all_results)}")
    print(f"  Male        : {males}")
    print(f"  Female      : {females}")
    if ages:
        print(f"  Avg Age     : {np.mean(ages):.1f} years")
        print(f"  Age Range   : {min(ages)} – {max(ages)} years")
    print(f"{'='*50}")


# ─────────────────────────────────────────────
# Webcam Real-time
# ─────────────────────────────────────────────

def predict_webcam(model: GenderAgeModel, camera_id: int = 0):
    """
    Webcam లేదా CCTV stream నుండి real-time prediction.

    RTSP stream కోసం camera_id కి బదులు URL ఇవ్వు:
        rtsp://username:password@ip_address:554/stream
    """
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"[ERROR] Camera {camera_id} open చేయలేకపోయాం!")
        return

    print("[INFO] Real-time prediction started")
    print("[INFO] 'q' press చేస్తే quit అవుతుంది")

    frame_count = 0
    detect_every = 5   # ప్రతి 5 frames కి ఒకసారి detect (performance కోసం)
    last_results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read చేయలేకపోయాం, stopping...")
            break

        frame_count += 1

        # ప్రతి N frames కి detect + predict
        if frame_count % detect_every == 0:
            last_results = _process_frame(model, frame)
        else:
            # Previous results తో boxes మాత్రమే draw
            for r in last_results:
                if "box" in r:
                    x1, y1, x2, y2 = r["box"]
                    color = GENDER_COLOR[r["gender"]]
                    label = f"{r['gender']} | Age: {r['age']}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        # FPS display
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("CCTV — Gender + Age Detection (q to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Webcam stopped")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Gender + Age Prediction"
    )

    # Input source — ఒక్కటి choose చేయాలి
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",  type=str, help="Single image path")
    group.add_argument("--folder", type=str, help="Folder of images")
    group.add_argument("--webcam", action="store_true", help="Webcam/CCTV real-time")

    parser.add_argument(
        "--model",
        type=str,
        default="models/best_model.pth",
        help="Trained model path (default: models/best_model.pth)"
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Result image save path (single image mode)"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Result images save folder (folder mode)"
    )
    parser.add_argument(
        "--camera_id",
        type=int,
        default=0,
        help="Camera ID లేదా RTSP URL index (default: 0)"
    )
    parser.add_argument(
        "--no_show",
        action="store_true",
        help="Window show చేయకూడదు (server mode కోసం)"
    )

    args = parser.parse_args()

    # Model load
    model = load_model(args.model)

    if args.image:
        predict_image(
            model,
            args.image,
            save_path=args.save,
            show=not args.no_show
        )

    elif args.folder:
        predict_folder(model, args.folder, save_dir=args.save_dir)

    elif args.webcam:
        predict_webcam(model, camera_id=args.camera_id)


if __name__ == "__main__":
    main()
