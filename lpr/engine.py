import json
import time

import cv2

from lpr.charcnn import PlateOCR
from lpr.hog_detector import HogSvmDetector
from lpr.paths import data_root
from lpr.vision import annotate
from lpr.yolo_detector import YoloDetector


class PlateSystem:
    def __init__(self):
        root = data_root()
        ocr_path = root / "models" / "charcnn.pt"
        hog_path = root / "models" / "hog_svm.joblib"
        yolo_path = root / "models" / "yolov8n_plate.pt"
        manifest = root / "models" / "manifest.json"
        conf, imgsz = 0.25, 416
        if manifest.exists():
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            conf = meta.get("yolo_conf", conf)
            imgsz = meta.get("yolo_imgsz", imgsz)
        missing = [str(p) for p in (ocr_path, hog_path, yolo_path) if not p.exists()]
        if missing:
            raise FileNotFoundError("模型未训练完成，请先运行 scripts/train_and_eval.py。缺少: " + ", ".join(missing))
        self.ocr = PlateOCR(ocr_path)
        self.hog = HogSvmDetector(hog_path)
        self.yolo = YoloDetector(yolo_path, conf=conf, imgsz=imgsz)
        self.yolo_conf = conf

    def _recognize(self, image, boxes):
        plates = []
        t0 = time.perf_counter()
        for box in boxes:
            text, conf = self.ocr.read_from_scene(image, box)
            plates.append(
                {
                    "bbox": [round(float(box[0]), 1), round(float(box[1]), 1), round(float(box[2]), 1), round(float(box[3]), 1)],
                    "det_conf": round(float(box[4]), 4),
                    "text": text,
                    "conf": round(float(conf), 4),
                }
            )
        return plates, (time.perf_counter() - t0) * 1000

    def run(self, image, algorithm):
        if algorithm == "yolov8":
            t0 = time.perf_counter()
            boxes = self.yolo.detect(image)
            det_ms = (time.perf_counter() - t0) * 1000
        elif algorithm == "hogsvm":
            t0 = time.perf_counter()
            boxes = self.hog.detect(image)
            det_ms = (time.perf_counter() - t0) * 1000
        else:
            raise ValueError("algorithm 只能是 yolov8 或 hogsvm")
        plates, rec_ms = self._recognize(image, boxes)
        vis = annotate(image, plates)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("结果图编码失败")
        return {
            "algorithm": algorithm,
            "plates": plates,
            "detect_ms": round(det_ms, 1),
            "recog_ms": round(rec_ms, 1),
            "elapsed_ms": round(det_ms + rec_ms, 1),
            "image_jpg": buf.tobytes(),
        }
