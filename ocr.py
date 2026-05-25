from ultralytics import YOLO
import easyocr
import cv2

model = YOLO("runs/detect/receipt_model/weights/best.pt")
# OCR model
reader = easyocr.Reader(['en'])
img = cv2.imread("images/receipt.png")

# detect receipt
results = model(img, conf=0.25)[0]

# copy image
output = img.copy()

# loop detections
for box in results.boxes:

    # coordinates
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    # width and height
    w = x2 - x1
    h = y2 - y1

    # area
    area = w * h

    # skip small detections
    if area < 10000:
        continue

    # crop receipt
    crop = img[y1:y2, x1:x2]

    # OCR
    texts = reader.readtext(crop)

    print("\n========== RECEIPT TEXT ==========\n")

    # sort by y first
    texts = sorted(texts, key=lambda x: x[0][0][1])

    lines = []
    current_line = []

    previous_y = None

    # group texts into lines
    for text in texts:

        box_coords = text[0]
        detected_text = text[1]

        x = box_coords[0][0]
        y = box_coords[0][1]

        # first line
        if previous_y is None:
            current_line.append((x, detected_text))
            previous_y = y
            continue

        # same line
        if abs(y - previous_y) < 20:
            current_line.append((x, detected_text))

        # new line
        else:
            # sort left -> right
            current_line = sorted(current_line, key=lambda t: t[0])

            # merge line
            line_text = " ".join([t[1] for t in current_line])

            lines.append(line_text)

            # start new line
            current_line = [(x, detected_text)]

        previous_y = y

    # last line
    if current_line:

        current_line = sorted(current_line, key=lambda t: t[0])

        line_text = " ".join([t[1] for t in current_line])

        lines.append(line_text)

    # final text
    full_text = "\n".join(lines)

    print(full_text)

    # save txt
    with open("receipt.txt", "w") as f:
        f.write(full_text)

    # draw box
    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        3
    )

    # label
    cv2.putText(
        output,
        "receipt",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

# show result
cv2.imshow("Receipt OCR", output)

cv2.waitKey(0)
cv2.destroyAllWindows()
