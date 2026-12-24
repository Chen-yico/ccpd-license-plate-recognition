"""比较不同车牌矫正方式对 CharCNN 整牌识别的影响。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpr.charcnn import PlateOCR
from lpr.io_utils import imread
from lpr.paths import data_root
from lpr.vision import _plate_quad, order_points, plate_corners, rectify_plate, warp_plate


def load_test(root):
    rows = []
    with (root / "meta.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] == "test" and not rec["augmented"]:
                rows.append(rec)
    return rows


def minrect_warp(image, box, size=(220, 70)):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    mx = int(max(2, (x2 - x1) * 0.08))
    my = int(max(2, (y2 - y1) * 0.12))
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(width - 1, x2 + mx), min(height - 1, y2 + my)
    crop = image[y1:y2, x1:x2]
    quad = _plate_quad(crop)
    if quad is None:
        return None
    quad = order_points(quad)
    quad[:, 0] += x1
    quad[:, 1] += y1
    return warp_plate(image, quad, size=size)


def quad_iou(a, b):
    if a is None or b is None:
        return 0.0
    pa = order_points(a).astype(np.int32)
    pb = order_points(b).astype(np.int32)
    canvas = np.zeros((720, 1280), np.uint8)
    # 用相对坐标画到固定画布，避免原图尺寸差异
    def norm(pts):
        pts = pts.astype(np.float32)
        mn = pts.min(axis=0)
        mx = pts.max(axis=0)
        span = np.maximum(mx - mn, 1.0)
        out = (pts - mn) / span
        out[:, 0] = out[:, 0] * 200 + 20
        out[:, 1] = out[:, 1] * 80 + 20
        return out.astype(np.int32)

    ma = np.zeros((120, 240), np.uint8)
    mb = np.zeros((120, 240), np.uint8)
    cv2.fillConvexPoly(ma, norm(pa), 1)
    cv2.fillConvexPoly(mb, norm(pb), 1)
    inter = np.logical_and(ma, mb).sum()
    union = np.logical_or(ma, mb).sum()
    return float(inter) / float(union + 1e-6)


def main():
    root = data_root()
    rows = load_test(root)
    ocr = PlateOCR(root / "models" / "charcnn.pt")
    names = ["gt_warp", "cur_rectify", "minrect", "raw", "best_conf"]
    stats = {n: {"exact": 0, "n": 0, "subset": defaultdict(lambda: [0, 0])} for n in names}
    iou_sum = {"corners": 0.0, "minrect": 0.0, "n": 0}
    log = (ROOT / "data" / "diagnose_rectify.log").open("w", encoding="utf-8")

    def emit(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    for idx, rec in enumerate(rows, start=1):
        image = imread(rec["image"])
        if image is None:
            continue
        gt = rec["text"]
        views = {}
        try:
            views["gt_warp"] = warp_plate(image, rec["vertices"], size=(220, 70))
        except Exception:
            views["gt_warp"] = None
        views["cur_rectify"] = rectify_plate(image, rec["bbox"], size=(220, 70))
        views["minrect"] = minrect_warp(image, rec["bbox"])
        x1, y1, x2, y2 = [int(v) for v in rec["bbox"]]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        views["raw"] = cv2.resize(image[y1:y2, x1:x2], (220, 70)) if x2 > x1 and y2 > y1 else None

        corners = plate_corners(image, rec["bbox"])
        iou_sum["corners"] += quad_iou(corners, rec["vertices"])
        # minrect quad in image coords
        height, width = image.shape[:2]
        bx1, by1, bx2, by2 = [int(v) for v in rec["bbox"][:4]]
        mx = int(max(2, (bx2 - bx1) * 0.08))
        my = int(max(2, (by2 - by1) * 0.12))
        cx1, cy1 = max(0, bx1 - mx), max(0, by1 - my)
        crop = image[cy1 : min(height, by2 + my), cx1 : min(width, bx2 + mx)]
        q = _plate_quad(crop)
        if q is not None:
            q = order_points(q)
            q[:, 0] += cx1
            q[:, 1] += cy1
        iou_sum["minrect"] += quad_iou(q, rec["vertices"])
        iou_sum["n"] += 1

        best = ("", -1.0)
        for name in ("gt_warp", "cur_rectify", "minrect", "raw"):
            plate = views[name]
            pred, conf = ocr.read(plate) if plate is not None else ("", 0.0)
            stats[name]["n"] += 1
            stats[name]["exact"] += int(pred == gt)
            stats[name]["subset"][rec["subset"]][0] += int(pred == gt)
            stats[name]["subset"][rec["subset"]][1] += 1
            if name != "gt_warp" and conf > best[1]:
                best = (pred, conf)
        stats["best_conf"]["n"] += 1
        stats["best_conf"]["exact"] += int(best[0] == gt)
        stats["best_conf"]["subset"][rec["subset"]][0] += int(best[0] == gt)
        stats["best_conf"]["subset"][rec["subset"]][1] += 1
        if idx % 500 == 0:
            emit(f"进度 {idx}/{len(rows)}")

    emit("==== 矫正诊断 ====")
    n = max(1, iou_sum["n"])
    emit(f"角点相对IoU corners={iou_sum['corners']/n:.3f} minrect={iou_sum['minrect']/n:.3f}")
    for name in names:
        item = stats[name]
        emit(f"{name}: exact={item['exact']/max(1,item['n']):.3f}")
        for subset, (hit, total) in sorted(item["subset"].items()):
            emit(f"  {subset}: {hit/max(1,total):.3f}")
    log.close()


if __name__ == "__main__":
    main()
