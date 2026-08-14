"""
Gender Dataset Loader
"""

import os
from PIL import Image
from torch.utils.data import Dataset


class GenderDataset(Dataset):
    """
    Folder structure:
        root/Male/image1.jpg
        root/Female/image2.jpg
    """

    CLASSES = ["Male", "Female"]

    def __init__(self, root_dir, transform=None):
        self.root_dir  = root_dir
        self.transform = transform
        self.samples   = []
        self.class_to_idx = {cls: i for i, cls in enumerate(self.CLASSES)}

        for cls in self.CLASSES:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    self.samples.append((
                        os.path.join(cls_dir, fname),
                        self.class_to_idx[cls]
                    ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def class_counts(self):
        """Returns count per class for class imbalance info."""
        counts = {cls: 0 for cls in self.CLASSES}
        for _, label in self.samples:
            counts[self.CLASSES[label]] += 1
        return counts
