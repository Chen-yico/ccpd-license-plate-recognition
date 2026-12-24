"""在已训练的检测器上重新训练 CRNN，并重写测试集评估结果。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpr.crnn import PlateOCR, train_crnn
from lpr.hog_detector import HogSvmDetector
from lpr.paths import RESULTS_PATH, data_root
from lpr.yolo_detector import YoloDetector
from scripts.train_and_eval import evaluate, load_meta, original, pack_algo


def main():
    root = data_root()
    rows = load_meta(root)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = original(rows, "val")
    test_rows = original(rows, "test")
    model_dir = root / "models"
    old = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    crnn_info = train_crnn(train_rows, val_rows, model_dir / "crnn.pt", epochs=36)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    ocr = PlateOCR(model_dir / "crnn.pt")
    yolo = YoloDetector(model_dir / "yolov8n_plate.pt", conf=manifest["yolo_conf"], imgsz=manifest["yolo_imgsz"])
    hog = HogSvmDetector(model_dir / "hog_svm.joblib")
    metrics = evaluate(test_rows, yolo, hog, ocr)
    old["crnn"] = crnn_info
    old["algorithms"] = {
        "yolov8_crnn": pack_algo("yolov8_crnn", "YOLOv8 + CRNN", old["yolo"]["train_seconds"], crnn_info, metrics["yolov8_crnn"]),
        "hogsvm_crnn": pack_algo("hogsvm_crnn", "HOG-SVM + CRNN", old["hog"]["train_seconds"], crnn_info, metrics["hogsvm_crnn"]),
    }
    text = json.dumps(old, ensure_ascii=False, indent=2)
    RESULTS_PATH.write_text(text, encoding="utf-8")
    (root / "results.json").write_text(text, encoding="utf-8")
    for algo in old["algorithms"].values():
        det, e2e = algo["detection"], algo["end2end"]
        print(
            f"{algo['display']} 检测F1={det['f1']:.3f} 端到端Acc={e2e['accuracy']:.3f} "
            f"F1={e2e['f1']:.3f} 字符={algo['char_accuracy']:.3f} 推理={algo['infer_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
