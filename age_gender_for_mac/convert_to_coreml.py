"""
Convert PyTorch models to CoreML format
=========================================
Age   : age_model.pth   (ResNet18)      → age_model.mlpackage
Gender: best_model.pth  (EfficientNet)  → gender_model.mlpackage
"""

import torch
import torch.nn as nn
import coremltools as ct
import numpy as np
from torchvision import models
from torchvision.models import efficientnet_b0

WEIGHTS_DIR = "weights"
OUTPUT_DIR  = "weights"

AGE_CLASSES    = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60+"]
GENDER_CLASSES = ["Male", "Female"]

# =====================================
# GENDER MODEL DEFINITION
# =====================================

class GenderModel(nn.Module):
    def __init__(self):
        super().__init__()
        backbone       = efficientnet_b0(weights=None)
        self.features  = backbone.features
        self.shared_fc = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
        )
        self.age_head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.gender_head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=[2, 3])
        x = self.shared_fc[1](x)
        x = self.shared_fc[2](x)
        return self.gender_head(x)


# =====================================
# CONVERT AGE MODEL
# =====================================

print("=" * 50)
print("Converting Age Model (ResNet18)...")

age_ckpt = torch.load(
    f"{WEIGHTS_DIR}/age_model.pth",
    map_location="cpu", weights_only=False
)
age_model = models.resnet18(weights=None)
age_model.fc = nn.Linear(age_model.fc.in_features, 7)
age_model.load_state_dict(age_ckpt["model"])
age_model.eval()

# Trace with dummy input
dummy_input = torch.zeros(1, 3, 224, 224)
traced_age  = torch.jit.trace(age_model, dummy_input)

# Convert to CoreML — raw float32 tensor input (manual normalization in predict.py)
age_coreml = ct.convert(
    traced_age,
    inputs=[ct.TensorType(
        name="input_image",
        shape=(1, 3, 224, 224),
        dtype=np.float32
    )],
    outputs=[ct.TensorType(name="age_logits")],
    minimum_deployment_target=ct.target.macOS13,
    convert_to="mlprogram"
)

# Add metadata
age_coreml.short_description = "Age Classification — ResNet18 (7 classes)"
age_coreml.input_description["input_image"]  = "Face crop 224x224 RGB"
age_coreml.output_description["age_logits"]  = "Logits for 7 age classes: 0-10,10-20,20-30,30-40,40-50,50-60,60+"

age_coreml.save(f"{OUTPUT_DIR}/age_model.mlpackage")
print(f"Saved → {OUTPUT_DIR}/age_model.mlpackage")


# =====================================
# CONVERT GENDER MODEL (best_model.pth)
# =====================================

print("\nConverting Gender Model (EfficientNet best_model.pth)...")

gender_model = GenderModel()
gender_model.load_state_dict(
    torch.load(f"{WEIGHTS_DIR}/best_model.pth",
               map_location="cpu", weights_only=False),
    strict=False
)
gender_model.eval()

dummy_input    = torch.zeros(1, 3, 224, 224)
traced_gender  = torch.jit.trace(gender_model, dummy_input)

gender_coreml = ct.convert(
    traced_gender,
    inputs=[ct.TensorType(
        name="input_image",
        shape=(1, 3, 224, 224),
        dtype=np.float32
    )],
    outputs=[ct.TensorType(name="gender_logits")],
    minimum_deployment_target=ct.target.macOS13,
    convert_to="mlprogram"
)

gender_coreml.short_description = "Gender Classification — EfficientNet-B0 (Male/Female)"
gender_coreml.input_description["input_image"]    = "Face crop 224x224 RGB"
gender_coreml.output_description["gender_logits"] = "Logits for 2 gender classes: Male, Female"

gender_coreml.save(f"{OUTPUT_DIR}/gender_model.mlpackage")
print(f"Saved → {OUTPUT_DIR}/gender_model.mlpackage")

print("\n" + "=" * 50)
print("Conversion complete!")
print(f"  age_model.mlpackage    → {OUTPUT_DIR}/")
print(f"  gender_model.mlpackage → {OUTPUT_DIR}/")
print("=" * 50)
