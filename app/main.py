import base64
import json
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from lpr.engine import PlateSystem
from lpr.io_utils import imread
from lpr.paths import RESULTS_PATH, ROOT, data_root

app = FastAPI(title="车牌识别检测智慧大屏")
app.mount("/static", StaticFiles(directory=str(ROOT / "web")), name="static")

_system = None
_meta = None


def system():
    global _system
    if _system is None:
        _system = PlateSystem()
    return _system


def meta_rows():
    global _meta
    if _meta is None:
        path = data_root() / "meta.jsonl"
        rows = []
        if path.exists():
            with path.open(encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
        _meta = {row["id"]: row for row in rows}
    return _meta


def _pack(result, gt=None):
    plates = result["plates"]
    return {
        "algorithm": result["algorithm"],
        "display": "YOLOv8 + CornerNet + CharCNN" if result["algorithm"] == "yolov8" else "HOG-SVM + CornerNet + CharCNN",
        "plates": plates,
        "elapsed_ms": result["elapsed_ms"],
        "detect_ms": result["detect_ms"],
        "recog_ms": result["recog_ms"],
        "image": base64.b64encode(result["image_jpg"]).decode("ascii"),
        "gt": gt,
        "matched": bool(gt) and any(p["text"] == gt for p in plates),
    }


def _run(image, algorithm, gt=None):
    if image is None:
        raise HTTPException(400, "无法解析图片")
    eng = system()
    algos = ["yolov8", "hogsvm"] if algorithm == "both" else [algorithm]
    if any(a not in ("yolov8", "hogsvm") for a in algos):
        raise HTTPException(400, "algorithm 只能是 yolov8、hogsvm 或 both")
    return {"results": [_pack(eng.run(image, name), gt) for name in algos]}


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/overview")
def overview():
    if not RESULTS_PATH.exists():
        raise HTTPException(status_code=503, detail="请先运行 python scripts/train_and_eval.py 生成评估结果")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@app.get("/api/samples")
def samples(limit: int = 12):
    rows = [r for r in meta_rows().values() if r["split"] == "test" and not r["augmented"]]
    picked, seen = [], set()
    for row in rows:
        if row["subset"] not in seen:
            picked.append(row)
            seen.add(row["subset"])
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
async def detect(file: UploadFile = File(...), algorithm: str = Form("both")):
    data = await file.read()
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(400, "图片请小于 8MB")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    try:
        return _run(image, algorithm)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/detect-sample")
def detect_sample(sample_id: str = Form(...), algorithm: str = Form("both")):
    row = meta_rows().get(sample_id)
    if not row:
        raise HTTPException(404, "样本不存在")
    image = imread(row["image"])
    try:
        return _run(image, algorithm, gt=row["text"])
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/health")
def health():
    return {"ok": True, "results": RESULTS_PATH.exists()}
