from ultralytics import YOLO
model = YOLO("yolo26s-sem.pt")
model.train(data="/kaggle/working/data.yaml", epochs=15, imgsz=256, batch=16, fraction=1)