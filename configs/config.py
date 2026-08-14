"""
Training Configuration
"""

# Dataset
DATASET_DIR = "dataset"
CLASSES     = ["Male", "Female"]
IMAGE_SIZE  = 224

# Training
EPOCHS      = 300
BATCH_SIZE  = 32
LR          = 0.001
WEIGHT_DECAY = 1e-4

# Scheduler
STEP_SIZE   = 50
GAMMA       = 0.5

# Model
BACKBONE    = "efficientnet_b0"
DROPOUT     = 0.3
NUM_CLASSES = 2

# Paths
WEIGHTS_DIR = "weights"
BEST_MODEL  = "weights/best_model.pth"
FINAL_MODEL = "weights/final_model.pth"
ONNX_MODEL  = "weights/gender_model.onnx"
