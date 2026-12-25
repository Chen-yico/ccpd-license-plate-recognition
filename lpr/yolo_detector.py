from ultralytics import YOLO


class YoloDetector:
    def __init__(self, path, conf=0.25, imgsz=416, device="cpu"):
        self.model = YOLO(str(path))
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def detect(self, image, conf=None):
        result = self.model.predict(
            image,
            imgsz=self.imgsz,
            conf=self.conf if conf is None else conf,
            verbose=False,
            device=self.device,
        )[0]
        boxes = []
        if result.boxes is None:
            return boxes
        xyxy = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        for box, score in zip(xyxy, scores):
            x1, y1, x2, y2 = [float(v) for v in box]
            boxes.append((x1, y1, x2, y2, float(score)))
        return boxes
