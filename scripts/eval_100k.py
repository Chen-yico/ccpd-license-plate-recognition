"""Compare both recognizers on the same held-out scenes and detector boxes."""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpr.engine import PlateSystem
from lpr.io_utils import imread
from lpr.metrics import ScoreBag, iou_box
from lpr.paths import FULL_TARGET as FULL, PROCESSED_TARGET as DEMO
from scripts.compare_samples import extra_rows
from scripts.train_and_eval import evaluate, load_meta, pack_algo

CACHE = FULL / "baseline.jsonl"


def heldout(rows):
    return [r for r in rows if r["split"] == "test" and r["old_split"] not in ("train", "val")]


def baseline(rows):
    system = PlateSystem(DEMO)
    with CACHE.open("w", encoding="utf8") as out:
        for i, row in enumerate(rows, 1):
            image = imread(row["image"])
            result = {"digest": row["digest"]}
            for name, detector in [("yolov8_crnn", system.yolo), ("hogsvm_crnn", system.hog)]:
                start = time.perf_counter()
                boxes = detector.detect(image)
                ms = 1000 * (time.perf_counter() - start)
                result[name] = ([[float(v) for v in b] for b in boxes], ms)
                if detector is system.yolo:
                    match = next((b for b in boxes if iou_box(row["bbox"], b) >= .5), None)
                    result["old"] = match is not None and system.ocr.read_from_scene(image, match)[0] == row["text"]
            print(json.dumps(result), file=out)
            if i % 200 == 0:
                print("baseline", i, len(rows))


def tally(stats, key, before, after):
    s = stats.setdefault(key, dict(images=0, before=0, after=0, gained=0, lost=0))
    s["images"] += 1
    s["before"] += int(before)
    s["after"] += int(after)
    s["gained"] += int(after and not before)
    s["lost"] += int(before and not after)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def score(meta):
    system = PlateSystem(FULL)
    rows = heldout(meta)
    demo = load_meta(DEMO)
    seen = {r["text"] for dataset in (meta, demo) for r in dataset if r["split"] == "train"}
    cache = [json.loads(line) for line in CACHE.read_text().splitlines()]
    if [r["digest"] for r in rows] != [c["digest"] for c in cache]:
        raise RuntimeError("Run --baseline on the same images first")
    bags = defaultdict(lambda: defaultdict(ScoreBag))
    comparison, enhancement = {}, {}
    for i, (row, cached) in enumerate(zip(rows, cache), 1):
        image = imread(row["image"])
        for name in ("yolov8_crnn", "hogsvm_crnn"):
            boxes, det_ms = cached[name]
            start = time.perf_counter()
            preds = [dict(bbox=b[:4], text=system.ocr.read_from_scene(image, b)[0]) for b in boxes]
            rec_ms = 1000 * (time.perf_counter() - start)
            for key in ("all", row["group"], row["subset"]):
                bags[name][key].add(row["bbox"], row["text"], preds, det_ms+rec_ms, det_ms, rec_ms)
            if name != "yolov8_crnn":
                continue
            match = next((p for p in preds if iou_box(row["bbox"], p["bbox"]) >= .5), None)
            hit = match is not None and match["text"] == row["text"]
            groups = ["all", row["subset"]]
            if row["luma"] < 55:
                groups.append("dark")
            if row["official"]:
                groups.append("test_1k")
            if row["text"] not in seen:
                groups.append("unseen_plate")
            for key in groups:
                tally(comparison, key, cached["old"], hit)
            hard = [k for k in groups if k in ("ccpd_blur", "ccpd_db", "dark")]
            if hard:
                raw = match is not None and system.ocr.read_from_scene(image, match["bbox"], enhance=False)[0] == row["text"]
                for key in hard:
                    tally(enhancement, key, raw, hit)
        if i % 500 == 0:
            print(i, comparison["all"])

    report = read(DEMO/"results.json")
    models = FULL/"models"
    manifest = read(models/"manifest.json")
    report["recognizer"] = manifest["recognizer"]
    report["dataset"] = {"name": manifest["source"], "source": "https://huggingface.co/datasets/" + manifest["source"]}
    report["preprocess"] = read(FULL/"preprocess_report.json")
    report["evaluated"] = len(rows)
    report["comparison"] = comparison
    report["enhancement"] = enhancement
    for key, model in [("corners", "corners"), ("charcnn", "plate_cnn")]:
        info = read(models/(model+".json"))
        if manifest["warm"]:
            info["warmup"] = read(FULL/f"trial_{manifest['warm']}"/(model+".json"))
            info["train_seconds"] += info["warmup"]["train_seconds"]
        report[key] = info
    for name, display, det in [("yolov8_crnn", "YOLOv8", "yolo"), ("hogsvm_crnn", "HOG-SVM", "hog")]:
        metrics = {k: v.summary() for k, v in bags[name].items()}
        report["algorithms"][name] = pack_algo(name, display+" + CornerNet + PlateCNN",
            report[det]["train_seconds"] + report["corners"]["train_seconds"], report["charcnn"], metrics)
        report["algorithms"][name]["detector_train_seconds"] = report[det]["train_seconds"]
    known = {r["digest"] for r in meta} | {r["digest"] for r in demo}
    years = [r for r in extra_rows(DEMO, known) if r["group"] != "difficulty"]
    result = evaluate(years, system.yolo, system.hog, system.ocr)
    report["datasets"] = {year: {algo: values[year] for algo, values in result.items()}
                          for year in sorted({r["group"] for r in years})}
    print(comparison, enhancement)
    tmp = FULL/"results.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(FULL/"results.json")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    meta = load_meta(FULL)
    with torch.inference_mode():
        if "--baseline" in sys.argv:
            baseline(heldout(meta))
        else:
            score(meta)
