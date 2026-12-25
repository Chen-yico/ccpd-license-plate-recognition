"""训练检测器、角点模型与 CharCNN，并在 CCPD 各子集上评估。"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ["WANDB_DISABLED"] = "true"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpr.ccpd import SUBSET_NAME
from lpr.charcnn import PlateOCR, train_charcnn
from lpr.corners import train_corners
from lpr.hog_detector import HogSvmDetector, train_hog
from lpr.io_utils import imread
from lpr.metrics import ScoreBag, iou_box, prf
from lpr.paths import RESULTS_PATH, data_root
from lpr.yolo_detector import YoloDetector


def load_meta(root):
    rows = []
    with (root / "meta.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def original(rows, split):
    return [r for r in rows if r["split"] == split and not r["augmented"]]


def train_yolo(root, epochs=6, imgsz=416, quick=False):
    from ultralytics import YOLO

    t0 = time.perf_counter()
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(root / "yolo" / "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        batch=16 if quick else 8,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,
        project=str(root / "runs"),
        name="plate_yolov8n",
        exist_ok=True,
        pretrained=True,
        fliplr=0.0,
        flipud=0.0,
        degrees=3.0,
        translate=0.08,
        scale=0.35,
        mosaic=0.4,
        close_mosaic=0,
        freeze=10 if quick else None,
        mixup=0.0,
        patience=4,
        plots=False,
        verbose=True,
        cache=False,
        amp=False,
        optimizer="AdamW",
        lr0=0.001,
    )
    weights = Path(model.trainer.best)
    if not weights.is_file():
        raise FileNotFoundError("未找到 YOLO best.pt")
    dest = root / "models" / "yolov8n_plate.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(weights.read_bytes())
    elapsed = time.perf_counter() - t0
    print(f"YOLOv8 训练完成，用时 {elapsed:.1f}s")
    return {"train_seconds": elapsed, "epochs": epochs, "imgsz": imgsz, "weights": str(dest)}


def tune_yolo(detector, val_rows):
    cached = []
    for rec in val_rows:
        image = imread(rec["image"])
        if image is None:
            continue
        boxes = detector.detect(image, conf=0.05)
        cached.append((rec["bbox"], boxes))
    best_conf, best_f1 = 0.25, -1.0
    for conf in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        tp = fp = fn = 0
        for gt, boxes in cached:
            preds = [b for b in boxes if b[4] >= conf]
            hit = False
            for box in preds:
                if (not hit) and iou_box(gt, box) >= 0.5:
                    tp += 1
                    hit = True
                else:
                    fp += 1
            if not hit:
                fn += 1
        _, _, f1 = prf(tp, fp, fn)
        if f1 > best_f1:
            best_f1, best_conf = f1, conf
    detector.conf = best_conf
    print(f"YOLO 验证最优 conf={best_conf:.2f} F1={best_f1:.3f}")
    return best_conf, best_f1


def evaluate(rows, yolo, hog, ocr):
    bags = {}

    def bag(algo, key):
        bags.setdefault(algo, {})
        bags[algo].setdefault(key, ScoreBag())
        return bags[algo][key]

    detectors = {"yolov8_crnn": yolo, "hogsvm_crnn": hog}
    for idx, rec in enumerate(rows, start=1):
        image = imread(rec["image"])
        if image is None:
            continue
        for name, detector in detectors.items():
            t0 = time.perf_counter()
            boxes = detector.detect(image)
            det_ms = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            preds = []
            for box in boxes:
                text, conf = ocr.read_from_scene(image, box)
                preds.append({"bbox": box[:4], "text": text, "conf": conf})
            rec_ms = (time.perf_counter() - t1) * 1000
            infer_ms = det_ms + rec_ms
            for key in ("all", rec["group"], rec["subset"]):
                bag(name, key).add(rec["bbox"], rec["text"], preds, infer_ms, det_ms, rec_ms)
        if idx % 20 == 0:
            print(f"评估进度 {idx}/{len(rows)}")
    return {algo: {key: value.summary() for key, value in group.items()} for algo, group in bags.items()}


def pack_algo(name, display, det_train, crnn_info, metrics):
    overall = metrics.get("all", {})
    by_group = {k: metrics[k] for k in ("base", "complex") if k in metrics}
    by_subset = {}
    for key, value in metrics.items():
        if key in ("all", "base", "complex"):
            continue
        by_subset[key] = {"name": SUBSET_NAME.get(key, key), **value}
    return {
        "name": name,
        "display": display,
        "train_seconds": det_train + crnn_info["train_seconds"],
        "detector_train_seconds": det_train,
        "crnn_train_seconds": crnn_info["train_seconds"],
        "infer_ms": overall.get("infer_ms", 0),
        "detect_ms": overall.get("detect_ms", 0),
        "recog_ms": overall.get("recog_ms", 0),
        "detection": overall.get("detection", {}),
        "end2end": overall.get("end2end", {}),
        "char_accuracy": overall.get("char_accuracy", 0),
        "by_group": by_group,
        "by_subset": by_subset,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="课堂演示用较小输入和较少训练轮数")
    parser.add_argument("--reuse", action="store_true", help="在相同数据划分下续用已完成的各阶段权重")
    args = parser.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    np.random.seed(2026)
    torch.manual_seed(2026)
    root = data_root()
    rows = load_meta(root)
    train_rows = [r for r in rows if r["split"] == "train"]
    # 字符模型用原始+增强；检测器的验证与测试只用未增强原图，避免同一场景泄漏到增强副本
    train_det = original(rows, "train")
    val_rows = original(rows, "val")
    test_rows = original(rows, "test")
    print(f"划分 train={len(train_det)}(+aug {len(train_rows)-len(train_det)}) val={len(val_rows)} test={len(test_rows)}")

    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    def stage(filename, train):
        info_path = (model_dir / filename).with_suffix(".json")
        if args.reuse and info_path.exists() and (model_dir / filename).exists():
            return json.loads(info_path.read_text(encoding="utf-8"))
        info = train(model_dir / filename)
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        return info

    yolo_info = stage("yolov8n_plate.pt", lambda _: train_yolo(
        root, epochs=4 if args.quick else 10, imgsz=320 if args.quick else 416, quick=args.quick))
    corner_info = stage("corners.pt", lambda path: train_corners(train_det, val_rows, path, epochs=12))
    crnn_info = stage("charcnn.pt", lambda path: train_charcnn(
        train_rows, val_rows, path, epochs=10 if args.quick else 12, batch_size=256 if args.quick else 128))
    hog_info = stage("hog_svm.joblib", lambda path: train_hog(train_det, val_rows, path))

    ocr = PlateOCR(model_dir / "charcnn.pt")
    if ocr.corners is None:
        raise RuntimeError("角点模型加载失败，终止评估")
    torch.set_num_threads(4)
    yolo = YoloDetector(model_dir / "yolov8n_plate.pt", conf=0.05, imgsz=yolo_info["imgsz"])
    yolo_conf, yolo_f1 = tune_yolo(yolo, val_rows)
    yolo_info["conf"] = yolo_conf
    yolo_info["val_detect_f1"] = yolo_f1
    hog = HogSvmDetector(model_dir / "hog_svm.joblib")

    print("开始测试集评估...")
    t0 = time.perf_counter()
    metrics = evaluate(test_rows, yolo, hog, ocr)
    print(f"评估用时 {time.perf_counter() - t0:.1f}s")

    preprocess = json.loads((root / "preprocess_report.json").read_text(encoding="utf-8"))
    results = {
        "project": "车牌识别检测智慧大屏",
        "dataset": {
            "name": "CCPD 2019",
            "source": preprocess["source"],
            "reference": "https://github.com/detectRecog/CCPD",
            "groups": {
                "base": "标准场景（CCPD-Base）",
                "complex": "复杂场景（模糊、倾斜、天气、旋转、远近、过曝、新能源等）",
            },
        },
        "preprocess": preprocess,
        "charcnn": crnn_info,
        "corners": corner_info,
        "hog": hog_info,
        "yolo": yolo_info,
        "algorithms": {
            "yolov8_crnn": pack_algo("yolov8_crnn", "YOLOv8 + CornerNet + CharCNN", yolo_info["train_seconds"], crnn_info, metrics["yolov8_crnn"]),
            "hogsvm_crnn": pack_algo("hogsvm_crnn", "HOG-SVM + CornerNet + CharCNN", hog_info["train_seconds"], crnn_info, metrics["hogsvm_crnn"]),
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, ensure_ascii=False, indent=2)
    RESULTS_PATH.write_text(text, encoding="utf-8")
    (model_dir / "manifest.json").write_text(
        json.dumps({"yolo_conf": yolo_conf, "yolo_imgsz": yolo_info["imgsz"]}, indent=2),
        encoding="utf-8",
    )
    print("结果已写入", RESULTS_PATH)
    for key, algo in results["algorithms"].items():
        det, e2e = algo["detection"], algo["end2end"]
        print(
            f"{algo['display']} 检测P/R/F1/Acc={det['precision']:.3f}/{det['recall']:.3f}/{det['f1']:.3f}/{det['accuracy']:.3f} "
            f"端到端P/R/F1/Acc={e2e['precision']:.3f}/{e2e['recall']:.3f}/{e2e['f1']:.3f}/{e2e['accuracy']:.3f} "
            f"推理={algo['infer_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
