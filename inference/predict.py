import cv2
import torch
from banknote_cnn.models.digit_cnn import DigitCNN
from banknote_cnn.train.dataset import DigitDataset
from segment import segment_digits

model = DigitCNN().cuda()
model.load_state_dict(torch.load("../weights/digit_cnn.pth"))
model.eval()

def predict_digits(bin_img):
    digits = segment_digits(bin_img)
    result = ""

    with torch.no_grad():
        for d in digits:
            t = torch.tensor(d/255.0, dtype=torch.float32)
            t = t.unsqueeze(0).unsqueeze(0).cuda()
            pred = model(t).argmax(1).item()
            result += str(pred)

    return result
