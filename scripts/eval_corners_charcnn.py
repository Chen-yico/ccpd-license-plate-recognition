"""评估角点回归矫正后的 CharCNN 整牌准确率。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpr.charcnn import PlateOCR
from lpr.corners import CornerPredictor
from lpr.io_utils import imread, imwrite
from lpr.paths import data_root
from lpr.vision import order_points, warp_plate


def main():
    root = data_root()
    ocr = PlateOCR(root / "models" / "charcnn.pt")
    corners = CornerPredictor(root / "models" / "corners.pt")
    rows = []
    with (root / "meta.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] == "test" and not rec["augmented"]:
                rows.append(rec)
    hit = gt_hit = scene_hit = 0
    mae = 0.0
    sub = defaultdict(lambda: [0, 0, 0, 0])
    n = 0
    for i, rec in enumerate(rows, 1):
        image = imread(rec["image"])
        pred_quad = corners.predict(image, rec["bbox"])
        warped = corners.warp(image, rec["bbox"])
        text, _ = ocr.read(warped)
        gt_text, _ = ocr.read(warp_plate(image, rec["vertices"]))
        scene, _ = ocr.read_from_scene(image, rec["bbox"])
        hit += int(text == rec["text"])
        gt_hit += int(gt_text == rec["text"])
        scene_hit += int(scene == rec["text"])
        sub[rec["subset"]][0] += int(text == rec["text"])
        sub[rec["subset"]][1] += 1
        sub[rec["subset"]][2] += int(gt_text == rec["text"])
        sub[rec["subset"]][3] += int(scene == rec["text"])
        if pred_quad is not None:
            a = order_points(pred_quad)
            b = order_points(rec["vertices"])
            mae += float(np.mean(np.linalg.norm(a - b, axis=1)))
        n += 1
        if i % 1000 == 0:
            print("progress", i, flush=True)
    print(f"corner_charcnn {hit/n:.3f} gtwarp_charcnn {gt_hit/n:.3f} scene {scene_hit/n:.3f} mean_corner_px {mae/n:.2f}")
    for key, val in sorted(sub.items()):
        print(f"{key} pred {val[0]/val[1]:.3f} gt {val[2]/val[1]:.3f} scene {val[3]/val[1]:.3f} n {val[1]}")
    out = root / "debug_corners"
    out.mkdir(exist_ok=True)
    shown = 0
    for rec in rows:
        if rec["subset"] not in ("ccpd_tilt", "ccpd_rotate", "ccpd_db", "ccpd_base"):
            continue
        image = imread(rec["image"])
        canvas = np.vstack([warp_plate(image, rec["vertices"]), corners.warp(image, rec["bbox"])])
        imwrite(out / f"{rec['subset']}_{shown}.jpg", canvas)
        shown += 1
        if shown >= 8:
            break


if __name__ == "__main__":
    main()
