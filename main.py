from ultralytics import YOLO


model = YOLO('yolo26n.pt')

results = model('bear.jpeg')

results[0].show()
