import base64
import json
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from lpr.engine import PlateSystem
from lpr.io_utils import imread
from lpr.paths import REFERENCE_RESULTS, RESULTS_PATH, ROOT, data_root

app = FastAPI(title="车牌识别检测智慧大屏")
app.mount("/static", StaticFiles(directory=str(ROOT / "web")), name="static")

_system = None
_load_lock = Lock()
_meta = None


def system():
    global _system
    with _load_lock:
        if _system is None:
            _system = PlateSystem()
    return _system


def meta_rows():
    global _meta
    if _meta is None:
        path = data_root() / "meta.jsonl"
        rows = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    if row["image"] and row.get("old_split") not in ("train", "val"):
                        rows[row["id"]] = row
        _meta = rows
    return _meta


def _pack(result, gt=None):
    plates = result["plates"]
    detector = "YOLOv8" if result["algorithm"] == "yolov8" else "HOG-SVM"
    rectifier = " + CornerNet" if result["corners"] and not any(p.get("yellow") for p in plates) else ""
    return {
        "algorithm": result["algorithm"],
        "display": f"{detector}{rectifier} + {result['recognizer']}",
        "enhance": result["enhance"],
        "plates": plates,
        "elapsed_ms": result["elapsed_ms"],
        "detect_ms": result["detect_ms"],
        "recog_ms": result["recog_ms"],
        "image": base64.b64encode(result["image_jpg"]).decode("ascii"),
        "gt": gt,
        "matched": bool(gt) and any(p["text"] == gt for p in plates),
    }


def _run(image, algorithm, gt=None, enhance=True):
    if image is None:
        raise HTTPException(400, "无法解析图片")
    algos = ["yolov8", "hogsvm"] if algorithm == "both" else [algorithm]
    if any(a not in ("yolov8", "hogsvm") for a in algos):
        raise HTTPException(400, "algorithm 只能是 yolov8、hogsvm 或 both")
    eng = system()
    return {"results": [_pack(eng.run(image, name, enhance), gt) for name in algos]}


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/overview")
def overview():
    local = RESULTS_PATH.exists()
    path = RESULTS_PATH if local else REFERENCE_RESULTS
    if not path.exists():
        raise HTTPException(status_code=503, detail="请先运行 python scripts/train_and_eval.py 生成评估结果")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["local"] = local
    yellow = data_root()/"yellow/comparison.json"
    if yellow.exists() and (data_root()/"models/yellow_ocr.pt").exists():
        data["yellow"] = json.loads(yellow.read_text(encoding="utf8"))
    clpr = data_root()/"clpr"
    if (data_root()/"models/clpr.pt").exists() and (clpr/"scenes.json").exists():
        data["balanced_scenes"] = json.loads((clpr/"scenes.json").read_text(encoding="utf8"))
    return data


@app.get("/api/samples")
def samples(limit: int = 12):
    rows = [r for r in meta_rows().values() if r["split"] == "test" and not r["augmented"]]
    picked, seen = [], set()
    for row in rows:
        if row["subset"] not in seen:
            picked.append(row)
            seen.add(row["subset"])
    chosen = {r["id"] for r in picked}
    dark = next((r for r in rows if r.get("luma", 255) < 55 and r["id"] not in chosen), None)
    if dark:
        picked.append({**dark, "subset_name": dark["subset_name"] + " 低亮度"})
    for row in rows:
        if len(picked) >= limit:
            break
        if row["id"] not in {item["id"] for item in picked}:
            picked.append(row)
    return [
        {
            "id": row["id"],
            "subset": row["subset_name"],
            "group": "标准场景" if row["group"] == "base" else "复杂场景",
            "text": row["text"],
        }
        for row in picked[:limit]
    ]


@app.get("/api/image/{sample_id}")
def sample_image(sample_id: str):
    row = meta_rows().get(sample_id)
    if not row:
        raise HTTPException(404, "样本不存在")
    path = Path(row["image"])
    if not path.exists():
        raise HTTPException(404, "图片不存在")
    return FileResponse(path)


@app.get("/api/previews")
def previews():
    folder = data_root() / "preview"
    pairs = []
    for i in range(1, 5):
        if (folder / f"before_{i}.jpg").exists() and (folder / f"after_{i}.jpg").exists():
            item = {"before": f"/api/preview/before_{i}.jpg", "after": f"/api/preview/after_{i}.jpg"}
            if (folder / f"warp_{i}.jpg").exists():
                item["warp"] = f"/api/preview/warp_{i}.jpg"
            pairs.append(item)
    return pairs


@app.get("/api/preview/{name}")
def preview(name: str):
    if not name.startswith(("before_", "after_", "warp_")) or not name.endswith(".jpg"):
        raise HTTPException(404, "预览不存在")
    path = data_root() / "preview" / name
    if not path.exists():
        raise HTTPException(404, "预览不存在")
    return FileResponse(path)


@app.post("/api/detect")
def detect(file: UploadFile = File(...), algorithm: str = Form("both"), enhance: bool = Form(True)):
    data = file.file.read(8 * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(400, "上传图片为空")
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(400, "图片请小于 8MB")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    try:
        return _run(image, algorithm, enhance=enhance)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/detect-sample")
def detect_sample(sample_id: str = Form(...), algorithm: str = Form("both"), enhance: bool = Form(True)):
    row = meta_rows().get(sample_id)
    if not row:
        raise HTTPException(404, "样本不存在")
    image = imread(row["image"])
    try:
        return _run(image, algorithm, gt=row["text"], enhance=enhance)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/health")
def health():
    try:
        eng = system()
    except (FileNotFoundError, RuntimeError) as exc:
        return {"ok": False, "results": RESULTS_PATH.exists(), "detail": str(exc)}
    return {"ok": True, "results": RESULTS_PATH.exists(), "corners": eng.has_corners,
            "yellow": eng.yellow is not None, "province": getattr(eng.ocr,"province",None) is not None,
            "balanced": getattr(eng.ocr,"balanced",None) is not None}
