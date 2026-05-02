from ultralytics import YOLO

# model = YOLO('yolo26n.pt')
# results = model('bear.jpeg')
# results[0].show()

model = YOLO('yolo26n.pt')

model.train(
    data='./dataset/data.yaml',
    epochs=15,
    imgsz=640,
    batch=8,
    name="receipt_model",
    single_cls=True,
    device="mps" # Mac OS
)
