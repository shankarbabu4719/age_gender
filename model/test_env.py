import torch
import torchvision
import cv2
import numpy
import insightface
from PIL import Image
import tqdm

print("✅ torch:", torch.__version__)
print("✅ torchvision:", torchvision.__version__)
print("✅ opencv:", cv2.__version__)
print("✅ numpy:", numpy.__version__)
print("✅ insightface:", insightface.__version__)
print("✅ PIL: OK")
print("✅ tqdm: OK")
print()

if torch.backends.mps.is_available():
    print("Device: Apple M4 MPS - GPU Training supported!")
elif torch.cuda.is_available():
    print("Device: CUDA GPU")
else:
    print("Device: CPU")
