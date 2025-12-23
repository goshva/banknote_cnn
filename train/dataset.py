import cv2
import os
import torch
from torch.utils.data import Dataset

class DigitDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        for f in os.listdir(root):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                try:
                    label = int(f.split("_")[0])
                    self.samples.append((os.path.join(root, f), label))
                except ValueError:
                    print(f"Skipping {f}, cannot parse label")
        if len(self.samples) == 0:
            raise ValueError(f"No images found in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = img.astype("float32") / 255.0
        img = torch.tensor(img).unsqueeze(0)
        return img, label
