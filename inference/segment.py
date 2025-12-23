import cv2

def segment_digits(bin_img):
    contours,_ = cv2.findContours(
        bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        if h > 20 and w > 5:
            boxes.append((x,y,w,h))

    boxes.sort(key=lambda b: b[0])

    digits = []
    for x,y,w,h in boxes:
        d = bin_img[y:y+h, x:x+w]
        d = cv2.resize(d, (32,32))
        digits.append(d)

    return digits
