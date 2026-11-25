from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n-seg.pt")
    model.train(data="catlak.yaml", epochs=100, patience=25, imgsz=640, batch=16,
                workers=2, seed=0, project="runs", name="catlak")
