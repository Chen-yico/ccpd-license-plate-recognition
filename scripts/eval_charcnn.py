"""训练字符分类器，并在已有检测器上重写测试集指标。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpr.charcnn import PlateOCR, train_charcnn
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
    info = train_charcnn(train_rows, val_rows, model_dir / "charcnn.pt", epochs=10)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    ocr = PlateOCR(model_dir / "charcnn.pt")
    yolo = YoloDetector(model_dir / "yolov8n_plate.pt", conf=manifest["yolo_conf"], imgsz=manifest["yolo_imgsz"])
    hog = HogSvmDetector(model_dir / "hog_svm.joblib")
    print("开始测试集评估...")
    metrics = evaluate(test_rows, yolo, hog, ocr)
    old.pop("crnn", None)
    old.pop("datasets", None)
    old.pop("enhancement", None)
    old["charcnn"] = info
    old["algorithms"] = {
        "yolov8_crnn": pack_algo("yolov8_crnn", "YOLOv8 + CharCNN", old["yolo"]["train_seconds"], info, metrics["yolov8_crnn"]),
        "hogsvm_crnn": pack_algo("hogsvm_crnn", "HOG-SVM + CharCNN", old["hog"]["train_seconds"], info, metrics["hogsvm_crnn"]),
    }
    text = json.dumps(old, ensure_ascii=False, indent=2)
    RESULTS_PATH.write_text(text, encoding="utf-8")
    (model_dir / "charcnn.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    for algo in old["algorithms"].values():
        det, e2e = algo["detection"], algo["end2end"]
        print(
            f"{algo['display']} 检测Acc={det['accuracy']:.3f} F1={det['f1']:.3f} "
            f"端到端Acc={e2e['accuracy']:.3f} P={e2e['precision']:.3f} R={e2e['recall']:.3f} F1={e2e['f1']:.3f} "
            f"字符={algo['char_accuracy']:.3f} 推理={algo['infer_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
