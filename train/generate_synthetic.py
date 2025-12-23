import cv2
import numpy as np
import random
import os
from tqdm import trange

OUT_TRAIN = "./data/synthetic/train"
OUT_VAL   = "./data/synthetic/val"

os.makedirs(OUT_TRAIN, exist_ok=True)
os.makedirs(OUT_VAL, exist_ok=True)

def synth_digit(d):
    img = np.zeros((32,32), dtype=np.uint8)

    font = random.choice([
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX
    ])

    cv2.putText(
        img,
        str(d),
        (4,28),
        font,
        random.uniform(0.8,1.2),
        255,
        random.randint(1,3),
        cv2.LINE_AA
    )

    noise = np.random.randint(0,40,(32,32),dtype=np.uint8)
    img = cv2.subtract(img, noise)

    return img

for split, out in [("train", OUT_TRAIN), ("val", OUT_VAL)]:
    samples = 20000 if split == "train" else 2000
    for i in trange(samples):
        d = random.randint(0,9)
        img = synth_digit(d)
        cv2.imwrite(f"{out}/{d}_{i}.png", img)

print("Synthetic dataset generated.")
