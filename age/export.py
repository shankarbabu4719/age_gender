"""
Export trained gender model to ONNX format
Usage:
  python export.py
  python export.py --model weights/best_model.pth --output weights/gender_model.onnx
"""

import os
import argparse
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0


def export_onnx(model_path, output_path):
    device = torch.device("cpu")

    ckpt    = torch.load(model_path, map_location=device, weights_only=False)
    classes = ckpt["classes"]

    model = efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.classifier[1].in_features, len(classes))
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    dummy = torch.zeros(1, 3, 224, 224)

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input":  {0: "batch_size"},
            "output": {0: "batch_size"}
        },
        opset_version=11
    )

    print(f"Exported → {output_path}")
    print(f"Classes  : {classes}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="weights/best_model.pth")
    parser.add_argument("--output", default="weights/gender_model.onnx")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    export_onnx(args.model, args.output)
