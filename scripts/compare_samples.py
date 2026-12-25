"""在独立的 CCPD 年份样本与困难样本上验证两套检测器和 OCR 增强。"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lpr.ccpd import parse_ccpd_name
from lpr.engine import PlateSystem
from lpr.io_utils import imread
from lpr.metrics import iou_box
from lpr.paths import RESULTS_PATH, data_root
from scripts.train_and_eval import evaluate, load_meta


def extra_rows(root, known):
    # 只使用未参与本次训练、验证或主测试的原始图片。
    for folder in ("CCPD2019", "CCPD2020", "difficulty"):
        for path in sorted((root / "extra" / folder).rglob("*.jpg")):
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest in known:
                continue
            try:
                row = parse_ccpd_name(path.name)
            except (ValueError, IndexError):
                continue
            known.add(digest)
            row.update(group=folder, image=str(path))
            yield row


def compare_ocr(rows, detector, ocr):
    """复用相同的预测框，按整牌完全匹配统计开关增强的变化。"""
    scores = defaultdict(lambda: dict(images=0, before=0, after=0, gained=0, lost=0))
    for row in rows:
        image = imread(row["image"])
        if image is None:
            continue
        stat = scores[row["subset"]]
        stat["images"] += 1
        boxes = detector.detect(image)
        match = next((b for b in boxes if iou_box(row["bbox"], b) >= 0.5), None)
        if match is None:
            continue
        before, after = [
            ocr.read_from_scene(image, match, enhance=enabled)[0] == row["text"]
            for enabled in (False, True)
        ]
        stat["before"] += int(before)
        stat["after"] += int(after)
        stat["gained"] += int(after and not before)
        stat["lost"] += int(before and not after)
    return dict(scores)


def main():
    root = data_root()
    meta = load_meta(root)
    if any("digest" not in row for row in meta):
        raise SystemExit("需用新版 prepare_dataset.py 生成原图摘要后才能跨数据集去重")
    rows = list(extra_rows(root, {r["digest"] for r in meta}))
    if not rows:
        raise SystemExit("请在 data/processed/extra 下放置 CCPD2019、CCPD2020 或 difficulty 图片目录")
    system = PlateSystem()
    torch.set_num_threads(4)
    report = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    years = [r for r in rows if r["group"] != "difficulty"]
    result = evaluate(years, system.yolo, system.hog, system.ocr)
    report["datasets"] = {
        year: {algo: values[year] for algo, values in result.items() if year in values}
        for year in sorted({r["group"] for r in years})
    }
    difficult = [r for r in rows if r["group"] == "difficulty"]
    report["enhancement"] = compare_ocr(difficult, system.yolo, system.ocr)
    print(json.dumps(report["enhancement"], ensure_ascii=False, indent=2))
    RESULTS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
