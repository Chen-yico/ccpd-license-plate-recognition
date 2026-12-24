"""把 CCPD 原始图片清洗、划分、增强，并写成 YOLO 可训练目录。"""
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpr.ccpd import SUBSET_NAME, parse_ccpd_name
from lpr.io_utils import imread, imwrite
from lpr.paths import LINK, PROCESSED_TARGET, RAW_DIRS
from lpr.vision import warp_plate

# None 表示使用清洗后的全部分层划分，不再按课时抽样。
TRAIN_CAP = None
VAL_CAP = None
TEST_CAP = None


def ensure_junction():
    PROCESSED_TARGET.mkdir(parents=True, exist_ok=True)
    if LINK.exists():
        return LINK
    subprocess.check_call(["cmd", "/c", "mklink", "/J", str(LINK), str(PROCESSED_TARGET)])
    return LINK


def augment(image, rng):
    out = image.astype(np.float32)
    out = out * rng.uniform(0.55, 1.35) + rng.uniform(-35, 30)
    if rng.random() < 0.55:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (k, k), 0).astype(np.float32)
    if rng.random() < 0.7:
        out += rng.normal(0, rng.uniform(4, 16), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def yolo_line(bbox, width, height):
    x1, y1, x2, y2 = bbox
    bw = max(0.0, x2 - x1) / width
    bh = max(0.0, y2 - y1) / height
    xc = ((x1 + x2) / 2) / width
    yc = ((y1 + y2) / 2) / height
    vals = [min(1.0, max(0.0, v)) for v in (xc, yc, bw, bh)]
    if vals[2] < 0.01 or vals[3] < 0.01:
        return None
    return "0 " + " ".join(f"{v:.6f}" for v in vals)


def stratified_cap(items, cap, rng):
    if cap is None or cap <= 0 or len(items) <= cap:
        return list(items)
    by_subset = defaultdict(list)
    for item in items:
        by_subset[item["subset"]].append(item)
    for subset_items in by_subset.values():
        rng.shuffle(subset_items)
    total = len(items)
    raw = {key: cap * len(vals) / total for key, vals in by_subset.items()}
    alloc = {key: min(len(by_subset[key]), int(raw[key])) for key in by_subset}
    if cap >= len(by_subset):
        for key in by_subset:
            if alloc[key] == 0 and by_subset[key]:
                alloc[key] = 1
    leftover = cap - sum(alloc.values())
    if leftover < 0:
        donors = sorted(by_subset, key=lambda key: alloc[key], reverse=True)
        while leftover < 0:
            progressed = False
            for key in donors:
                if leftover >= 0:
                    break
                floor = 1 if cap >= len(by_subset) else 0
                if alloc[key] > floor:
                    alloc[key] -= 1
                    leftover += 1
                    progressed = True
            if not progressed:
                break
    order = sorted(by_subset, key=lambda key: (raw[key] - int(raw[key]), len(by_subset[key])), reverse=True)
    while leftover > 0:
        progressed = False
        for key in order:
            if leftover <= 0:
                break
            if alloc[key] < len(by_subset[key]):
                alloc[key] += 1
                leftover -= 1
                progressed = True
        if not progressed:
            break
    chosen = []
    for key, count in alloc.items():
        chosen.extend(by_subset[key][:count])
    rng.shuffle(chosen)
    return chosen


def collect_raw_files():
    files = []
    seen = set()
    for folder in RAW_DIRS:
        if not folder.exists():
            continue
        for path in folder.rglob("*.jpg"):
            key = str(path.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            files.append(path)
    return sorted(files)


def reset_yolo_dirs(yolo_root):
    for split in ("train", "train_aug", "val", "test"):
        for kind in ("images", "labels"):
            folder = yolo_root / kind / split
            if folder.exists():
                for old in folder.glob("*"):
                    if old.is_file():
                        old.unlink()
            folder.mkdir(parents=True, exist_ok=True)


def main():
    data_root = ensure_junction()
    yolo_root = data_root / "yolo"
    reset_yolo_dirs(yolo_root)
    preview = data_root / "preview"
    preview.mkdir(parents=True, exist_ok=True)

    removed = Counter()
    parsed = []
    seen = set()
    files = collect_raw_files()
    print(f"发现原始图片 {len(files)} 张")
    for path in files:
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest in seen:
            removed["duplicate"] += 1
            continue
        seen.add(digest)
        image = imread(path)
        if image is None:
            removed["unreadable"] += 1
            continue
        height, width = image.shape[:2]
        try:
            info = parse_ccpd_name(path.name)
        except Exception:
            removed["bad_label"] += 1
            continue
        x1, y1, x2, y2 = info["bbox"]
        if x2 <= 1 or y2 <= 1 or x1 >= width - 1 or y1 >= height - 1:
            removed["bad_box"] += 1
            continue
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(width - 1), x2), min(float(height - 1), y2)
        if (x2 - x1) < 16 or (y2 - y1) < 8:
            removed["too_small"] += 1
            continue
        info["bbox"] = [x1, y1, x2, y2]
        info["width"] = width
        info["height"] = height
        info["src"] = str(path)
        parsed.append(info)

    rng = random.Random(2026)
    by_subset = defaultdict(list)
    for item in parsed:
        by_subset[item["subset"]].append(item)
    splits = {"train": [], "val": [], "test": []}
    for subset, items in by_subset.items():
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * 0.20)))
        n_val = max(1, int(round(n * 0.10)))
        if n_test + n_val >= n:
            n_test, n_val = 1, 1
        splits["test"].extend(items[:n_test])
        splits["val"].extend(items[n_test : n_test + n_val])
        splits["train"].extend(items[n_test + n_val :])
    clean_splits = {name: len(items) for name, items in splits.items()}
    splits["train"] = stratified_cap(splits["train"], TRAIN_CAP, rng)
    splits["val"] = stratified_cap(splits["val"], VAL_CAP, rng)
    splits["test"] = stratified_cap(splits["test"], TEST_CAP, rng)

    meta_path = data_root / "meta.jsonl"
    records = []
    counter = 0
    preview_saved = 0
    aug_count = 0
    np_rng = np.random.default_rng(2026)

    def write_record(item, image, split, augmented):
        nonlocal counter, preview_saved, aug_count
        counter += 1
        stem = f"{counter:05d}"
        folder = "train_aug" if augmented else split
        image_path = yolo_root / "images" / folder / f"{stem}.jpg"
        label_path = yolo_root / "labels" / folder / f"{stem}.txt"
        line = yolo_line(item["bbox"], item["width"], item["height"])
        if line is None:
            removed["bad_box"] += 1
            return
        imwrite(image_path, image)
        label_path.write_text(line + "\n", encoding="utf-8")
        rec = {
            "id": stem,
            "split": split,
            "subset": item["subset"],
            "subset_name": SUBSET_NAME.get(item["subset"], item["subset"]),
            "group": item["group"],
            "text": item["text"],
            "bbox": [round(v, 2) for v in item["bbox"]],
            "vertices": [[round(x, 2), round(y, 2)] for x, y in item["vertices"]],
            "image": str(image_path).replace("\\", "/"),
            "augmented": augmented,
            "bright": item["bright"],
            "blur": item["blur"],
            "width": item["width"],
            "height": item["height"],
        }
        records.append(rec)
        if augmented:
            aug_count += 1
        if (not augmented) and preview_saved < 4 and split == "train":
            preview_saved += 1
            imwrite(preview / f"before_{preview_saved}.jpg", image)
            imwrite(preview / f"after_{preview_saved}.jpg", augment(image, np_rng))
            try:
                plate = warp_plate(image, item["vertices"], size=(220, 70))
                imwrite(preview / f"warp_{preview_saved}.jpg", plate)
            except Exception:
                pass

    for split, items in splits.items():
        for item in items:
            image = imread(item["src"])
            if image is None:
                removed["unreadable"] += 1
                continue
            write_record(item, image, split, False)
            if split == "train":
                write_record(item, augment(image, np_rng), split, True)

    with meta_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    yaml = yolo_root / "data.yaml"
    yaml.write_text(
        "\n".join(
            [
                "path: E:/lprdata/yolo",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: plate",
                "",
            ]
        ),
        encoding="utf-8",
    )
    subset_counts = Counter(r["subset"] for r in records if not r["augmented"])
    split_counts = Counter(r["split"] for r in records if not r["augmented"])
    report = {
        "source": "CCPD 2019（参考文献 https://github.com/detectRecog/CCPD ；图片来自 Hugging Face zenitsu09/ccpd-subset-30k，并合并已有 ccpd_test_1k）",
        "raw": len(files),
        "removed": dict(removed),
        "removed_total": int(sum(removed.values())),
        "clean": int(sum(clean_splits.values())),
        "clean_splits": clean_splits,
        "splits": dict(split_counts),
        "train_cap": TRAIN_CAP,
        "val_cap": VAL_CAP,
        "test_cap": TEST_CAP,
        "augmented": aug_count,
        "by_subset": {SUBSET_NAME.get(k, k): int(v) for k, v in sorted(subset_counts.items())},
        "methods": [
            "MD5 去重",
            "无法解码图像剔除",
            "CCPD 文件名标注合法性检查",
            "越界框与过小车牌剔除",
            "亮度与对比度扰动",
            "高斯模糊",
            "高斯噪声",
        ],
        "note": "水平翻转未使用，避免车牌字符被镜像。增强只进入训练集。本轮使用清洗后的全部分层划分。",
    }
    (data_root / "preprocess_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
