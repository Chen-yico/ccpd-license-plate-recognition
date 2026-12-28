import json
import time
from threading import Lock

import cv2
import torch

from lpr.charcnn import PlateOCR
from lpr.hog_detector import HogSvmDetector
from lpr.paths import data_root
from lpr.vision import annotate
from lpr.yolo_detector import YoloDetector


class PlateSystem:
    def __init__(self, root=None, device="cpu"):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self._lock = Lock()
        root = root or data_root()
        ocr_path = root / "models" / "charcnn.pt"
        hog_path = root / "models" / "hog_svm.joblib"
        yolo_path = root / "models" / "yolov8n_plate.pt"
        manifest = root / "models" / "manifest.json"
        conf, imgsz = 0.25, 416
        if manifest.exists():
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            conf = meta.get("yolo_conf", conf)
            imgsz = meta.get("yolo_imgsz", imgsz)
        self.context = manifest.exists() and meta.get("recognizer") == "PlateCNN"
        if self.context:
            ocr_path = root / "models" / "plate_cnn.pt"
        missing = [str(p) for p in (ocr_path, hog_path, yolo_path) if not p.exists()]
        if missing:
            raise FileNotFoundError("模型未训练完成，请先运行 scripts/train_and_eval.py。缺少: " + ", ".join(missing))
        if self.context:
            from lpr.plate_cnn import ContextOCR
            self.ocr = ContextOCR(ocr_path.parent, device)
        else:
            self.ocr = PlateOCR(ocr_path)
        self.has_corners = self.ocr.corners is not None
        self.hog = HogSvmDetector(hog_path)
        self.yolo = YoloDetector(yolo_path, conf=conf, imgsz=imgsz, device=device)
        self.yolo_conf = conf
        self.yellow = None
        if self.context and all((root/"models"/f"yellow_{k}.pt").exists() for k in ("ocr","det")):
            from lpr.yellow import YellowBranch
            self.yellow = YellowBranch(root/"models",device)
            self.yellow.balanced = self.ocr.balanced

    def _recognize(self, image, boxes, enhance):
        plates = []
        t0 = time.perf_counter()
        for box in boxes:
            use_yellow = False
            if self.yellow:
                from lpr.yellow import yellow_box
                use_yellow = yellow_box(image, box)
            if use_yellow:
                text, conf = self.yellow.read(image, box, enhance)
                if conf < .82:
                    other, score = self.ocr.read_from_scene(image, box, enhance=enhance)
                    if score > .96:
                        text, conf, use_yellow = other, score, False
            else:
                text, conf = self.ocr.read_from_scene(image, box, enhance=enhance)
            plates.append(
                {
                    "bbox": [round(float(box[0]), 1), round(float(box[1]), 1), round(float(box[2]), 1), round(float(box[3]), 1)],
                    "det_conf": round(float(box[4]), 4),
                    "text": text,
                    "yellow": use_yellow,
                    "conf": round(float(conf), 4),
                }
            )
        return plates, (time.perf_counter() - t0) * 1000

    def run(self, image, algorithm, enhance=True):
        with self._lock:
            return self._run(image, algorithm, enhance)

    def _run(self, image, algorithm, enhance):
        if algorithm == "yolov8":
            t0 = time.perf_counter()
            boxes = self.yolo.detect(image)
            if self.yellow:
                boxes = self.yellow.detect(image, boxes, self.yolo)
            det_ms = (time.perf_counter() - t0) * 1000
        elif algorithm == "hogsvm":
            t0 = time.perf_counter()
            boxes = self.hog.detect(image)
            det_ms = (time.perf_counter() - t0) * 1000
        else:
            raise ValueError("algorithm 只能是 yolov8 或 hogsvm")
        plates, rec_ms = self._recognize(image, boxes, enhance)
        vis = annotate(image, plates)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("结果图编码失败")
        return {
            "algorithm": algorithm,
            "corners": self.has_corners,
            "recognizer": "PlateCNN（黄牌）" if any(p["yellow"] for p in plates) else ("PlateCNN" if self.context else "CharCNN"),
            "enhance": enhance,
            "plates": plates,
            "detect_ms": round(det_ms, 1),
            "recog_ms": round(rec_ms, 1),
            "elapsed_ms": round(det_ms + rec_ms, 1),
            "image_jpg": buf.tobytes(),
        }
