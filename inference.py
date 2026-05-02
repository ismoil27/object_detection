from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/receipt_model/weights/best.pt")

# results = model("images/checks.jpg", conf=0.25)[0]
results = model("images/holding_receipt.webp", conf=0.25)[0]

img = results.orig_img.copy()

H, W, _ = img.shape

for box in results.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    conf = float(box.conf[0])

    w = x2 - x1
    h = y2 - y1
    area = w * h

    aspect_ratio = h / w if w > 0 else 0

    # remove too wide objects (like hand)
    if aspect_ratio < 1.5:
        continue

    # remove very large side objects
    if w > W * 0.6:
        continue

    # remove weak detections
    if conf < 0.3:
        continue

    # draw
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 3)

    cv2.putText(img, f"receipt {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2)

cv2.imshow("Filtered", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
