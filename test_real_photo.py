import urllib.request
import os
import cv2
import torch
from models.digit_cnn import DigitCNN

# ---------------------------
# Configuration
# ---------------------------
IMAGE_URL = "https://raw.githubusercontent.com/goshva/moneyTracker/main/photos/photo_22_2025-04-29_06-38-43.jpg"
LOCAL_PATH = "temp_test.jpg"

MODEL_PATH = r"C:\banknote_cnn\weights\digit_cnn.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Download the image
# ---------------------------
print("Downloading image…")
urllib.request.urlretrieve(IMAGE_URL, LOCAL_PATH)
print(f"Saved to {LOCAL_PATH}")

# ---------------------------
# Load model
# ---------------------------
print("Loading model…")
model = DigitCNN().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ---------------------------
# Preprocess
# ---------------------------
def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise Exception("Failed to load image")

    # Resize to expected input (32x32)
    img = cv2.resize(img, (32, 32))

    # Optional: threshold for contrast (adjust threshold if needed)
    _, img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)

    img = img.astype("float32") / 255.0
    tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0)  # 1x1x32x32
    return tensor

print("Preprocessing image…")
img_tensor = preprocess_image(LOCAL_PATH).to(DEVICE)

# ---------------------------
# Inference
# ---------------------------
with torch.no_grad():
    output = model(img_tensor)
    pred = torch.argmax(output, dim=1).item()

print(f"Predicted digit: {pred}")
