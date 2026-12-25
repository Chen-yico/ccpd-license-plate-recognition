"""诊断当前 CharCNN 与 GitHub LPRNet 预训练权重在 CCPD 测试集上的识别上限。"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpr.charcnn import PlateOCR as CharOCR
from lpr.io_utils import imread
from lpr.lprnet import PRETRAIN_CHARS, greedy_decode, load_pretrained, to_tensor
from lpr.paths import data_root
from lpr.vision import rectify_plate, warp_plate


def load_test(root):
    rows = []
    with (root / "meta.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] == "test" and not rec["augmented"]:
                rows.append(rec)
    return rows


def char_acc(pred, gt):
    n = max(len(gt), 1)
    hit = sum(a == b for a, b in zip(pred, gt))
    return hit / n


def summarize(name, stats):
    n = max(1, stats["n"])
    print(
        f"{name}: n={stats['n']} exact={stats['exact']/n:.3f} "
        f"char={stats['char']/n:.3f} len_ok={stats['len_ok']/n:.3f}"
    )
    for subset, item in sorted(stats["subset"].items()):
        m = max(1, item["n"])
        print(f"  {subset}: n={item['n']} exact={item['exact']/m:.3f} char={item['char']/m:.3f}")


def add(stats, rec, pred):
    gt = rec["text"]
    stats["n"] += 1
    stats["exact"] += int(pred == gt)
    stats["char"] += char_acc(pred, gt)
    stats["len_ok"] += int(len(pred) == len(gt))
    item = stats["subset"][rec["subset"]]
    item["n"] += 1
    item["exact"] += int(pred == gt)
    item["char"] += char_acc(pred, gt)
    if pred != gt:
        stats["pos"][min(len(pred), len(gt))] += 0
        for i, (a, b) in enumerate(zip(pred, gt)):
            if a != b:
                stats["pos"][i] += 1
        if len(pred) != len(gt):
            stats["len_err"] += 1


def empty_stats():
    return {
        "n": 0,
        "exact": 0,
        "char": 0.0,
        "len_ok": 0,
        "len_err": 0,
        "pos": Counter(),
        "subset": defaultdict(lambda: {"n": 0, "exact": 0, "char": 0.0}),
    }


@torch.no_grad()
def lpr_read(net, plate):
    logits = net(to_tensor(plate).unsqueeze(0))[0]
    text, conf = greedy_decode(logits, PRETRAIN_CHARS, len(PRETRAIN_CHARS) - 1)
    return text, conf


def main():
    torch.set_num_threads(max(1, 8))
    log_path = ROOT / "data" / "diagnose_ocr.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w", encoding="utf-8")

    def emit(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    root = data_root()
    rows = load_test(root)
    char_ocr = CharOCR(root / "models" / "charcnn.pt")
    lpr_path = ROOT / "data" / "downloads" / "Final_LPRNet_model.pth"
    lpr = load_pretrained(lpr_path)
    bags = {k: empty_stats() for k in (
        "char_gt_warp",
        "char_rectify_gtbox",
        "char_scene_gtbox",
        "lpr_gt_warp",
        "lpr_rectify_gtbox",
        "lpr_raw_gtbox",
    )}
    fail_examples = []
    for idx, rec in enumerate(rows, start=1):
        image = imread(rec["image"])
        if image is None:
            continue
        try:
            warped = warp_plate(image, rec["vertices"], size=(220, 70))
        except Exception:
            warped = None
        rectified = rectify_plate(image, rec["bbox"], size=(220, 70))
        x1, y1, x2, y2 = [int(v) for v in rec["bbox"]]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        raw = cv2.resize(image[y1:y2, x1:x2], (220, 70)) if x2 > x1 and y2 > y1 else None

        if warped is not None:
            pred, _ = char_ocr.read(warped)
            add(bags["char_gt_warp"], rec, pred)
            pred_l, _ = lpr_read(lpr, warped)
            add(bags["lpr_gt_warp"], rec, pred_l)
        if rectified is not None:
            pred, _ = char_ocr.read(rectified)
            add(bags["char_rectify_gtbox"], rec, pred)
            pred_l, _ = lpr_read(lpr, rectified)
            add(bags["lpr_rectify_gtbox"], rec, pred_l)
        if raw is not None:
            pred_l, _ = lpr_read(lpr, raw)
            add(bags["lpr_raw_gtbox"], rec, pred_l)
        pred, _ = char_ocr.read_from_scene(image, rec["bbox"])
        add(bags["char_scene_gtbox"], rec, pred)
        if pred != rec["text"] and len(fail_examples) < 12:
            fail_examples.append((rec["subset"], rec["text"], pred))
        if idx % 500 == 0:
            emit(f"进度 {idx}/{len(rows)}")

    emit("==== 诊断结果 ====")
    for name, stats in bags.items():
        n = max(1, stats["n"])
        emit(
            f"{name}: n={stats['n']} exact={stats['exact']/n:.3f} "
            f"char={stats['char']/n:.3f} len_ok={stats['len_ok']/n:.3f}"
        )
        for subset, item in sorted(stats["subset"].items()):
            m = max(1, item["n"])
            emit(f"  {subset}: n={item['n']} exact={item['exact']/m:.3f} char={item['char']/m:.3f}")
        emit(f"  错位计数 {dict(stats['pos'])}")
        emit(f"  长度错误 {stats['len_err']}")
    emit("CharCNN 失败样例:")
    for item in fail_examples:
        emit(f"  {item}")
    log.close()


if __name__ == "__main__":
    main()
