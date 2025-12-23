import os
import torch
from torch.utils.data import DataLoader
from torch import nn, optim

from models.digit_cnn import DigitCNN
from train.dataset import DigitDataset

# --------------------------------------------------
# Resolve project root safely
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_DIR = os.path.join(BASE_DIR, "data", "synthetic", "train")
VAL_DIR   = os.path.join(BASE_DIR, "data", "synthetic", "val")
WEIGHTS   = os.path.join(BASE_DIR, "weights", "digit_cnn.pth")

# --------------------------------------------------
# Datasets and loaders
# --------------------------------------------------
train_ds = DigitDataset(TRAIN_DIR)
val_ds   = DigitDataset(VAL_DIR)

train_dl = DataLoader(train_ds, batch_size=128, shuffle=True)
val_dl   = DataLoader(val_ds, batch_size=128)

# --------------------------------------------------
# Model, optimizer, loss
# --------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DigitCNN().to(device)
opt = optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# --------------------------------------------------
# Training loop
# --------------------------------------------------
EPOCHS = 25

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for imgs, labels in train_dl:
        imgs, labels = imgs.to(device), labels.to(device)
        opt.zero_grad()
        outputs = model(imgs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        opt.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_dl)
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

# --------------------------------------------------
# Save weights
# --------------------------------------------------
os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
torch.save(model.state_dict(), WEIGHTS)
print(f"Model saved to {WEIGHTS}")
