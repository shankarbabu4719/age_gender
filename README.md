# Gender Classifier

Gender prediction (Male / Female) from face images using EfficientNet-B0.

---

## Why This Project

Age model already high accuracy tho vere person build chesaru.  
Gender model accuracy low ga undi — Indian traditional clothes (saree, kurta, salwar) tho confuse avutundi.  
So gender only fresh ga train cheyyadam — better data tho better accuracy ravali.

---

## Plan & Flow

```
Step 1 — Data Collect
      Raw images (Male / Female separately)
              │
              ▼
Step 2 — Face Crop
      crop_faces.py → InsightFace face detect → face crop save
      90% train  /  10% val  (automatic split)
              │
              ▼
Step 3 — Train
      train.py → EfficientNet-B0 (ImageNet pretrained)
      300 epochs  |  early stopping (30 epochs no improve → stop)
      Best model auto save
              │
              ▼
Step 4 — Predict
      predict.py → single image or folder
      Gender label + confidence drawn on image
              │
              ▼
Step 5 — Export (optional)
      export.py → .pth → .onnx
              │
              ▼
Step 6 — Integrate
      Age model  (from other person, high accuracy)  +
      Gender model (this project, new trained)
              │
              ▼
      Complete Age + Gender Pipeline
```

---

## Project Structure

```
new_age_gender/
├── crop_faces.py         ← Step 2: face crop from raw images
├── train.py              ← Step 3: model training
├── predict.py            ← Step 4: inference
├── export.py             ← Step 5: export to ONNX
├── configs/
│   └── config.py         ← all hyperparameters and paths
├── utils/
│   ├── dataset.py        ← dataset loader
│   └── transforms.py     ← image augmentation
├── dataset/
│   ├── train/
│   │   ├── Male/         ← face crops (auto filled by crop_faces.py)
│   │   └── Female/
│   └── val/
│       ├── Male/
│       └── Female/
├── weights/
│   ├── best_model.pth    ← best val accuracy model
│   └── final_model.pth   ← last epoch model
└── outputs/              ← prediction result images
```

---

## Setup

```bash
cd new_age_gender
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Step 2 — Face Crop

Prepare raw data folder like this:

```
raw_data/
├── Male/     ← add Male images here (any size, full body ok)
└── Female/   ← add Female images here
```

Run:
```bash
python crop_faces.py --input /path/to/raw_data
```

- InsightFace automatically detects face
- Crops face with padding
- Splits 90% train / 10% val
- Saves to `dataset/train/` and `dataset/val/`

---

## Step 3 — Train

```bash
python train.py
```

Config (`configs/config.py`):

| Parameter | Value |
|-----------|-------|
| Epochs | 300 (early stop at 30 no-improve) |
| Batch size | 32 |
| Learning rate | 0.001 |
| Backbone | EfficientNet-B0 (ImageNet pretrained) |
| Augmentation | Flip, Rotation, Color jitter |
| Split | 90% train / 10% val |

Saved models:
- `weights/best_model.pth` — best val accuracy
- `weights/final_model.pth` — last epoch

---

## Step 4 — Predict

```bash
# Single image
python predict.py --input /path/to/image.jpg --output outputs/

# Folder
python predict.py --input /path/to/folder --output outputs/results
```

---

## Step 5 — Export to ONNX

```bash
python export.py
# Output: weights/gender_model.onnx
```

---

## Step 6 — Final Integration

After training:

| Task | Model | Source |
|------|-------|--------|
| Age | `age_model.pth` | Other person (high accuracy) |
| Gender | `best_model.pth` | This project (new trained) |
| Face Detection | InsightFace buffalo_l | ONNX |

Combine both into `fresh.py` final pipeline.

---

## Notes

- Minimum recommended: 500+ images per class (Male, Female)
- Face crop images better than full body — model focuses on face features not clothes
- Early stopping prevents overfitting on 300 epoch run
- GPU available aite automatically use avutundi
