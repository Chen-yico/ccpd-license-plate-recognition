"""Prepare the 100k release, keeping the original demo split and official test out of training."""
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpr.ccpd import SUBSET_NAME, parse_ccpd_name
from lpr.io_utils import imwrite
from lpr.paths import FULL_TARGET as OUT, PROCESSED_TARGET as DEMO, ROOT
from lpr.vision import order_points, warp_plate
from scripts.prepare_dataset import augment

DOWNLOAD = ROOT / "data" / "downloads"
ARCHIVE = DOWNLOAD / "CCPD-YOLO-100k.zip"
SHA = "d5bb583b0dd61ec595ab93b6ff06e59c75a283b54d8217f49678920d7e647e4a"
SIZE = 5292302034



def entries():
    with zipfile.ZipFile(ARCHIVE) as z:
        for info in z.infolist():
            yield info.filename, z.read(info)


def digest(data):
    return hashlib.md5(data).hexdigest()


def make_crop(image, rec):
    x1, y1, x2, y2 = rec["bbox"]
    h, w = image.shape[:2]
    mx, my = .18 * (x2-x1), .18 * (y2-y1)
    left, top = max(0, int(x1-mx)), max(0, int(y1-my))
    right, bottom = min(w, int(x2+mx)+1), min(h, int(y2+my)+1)
    crop = cv2.resize(image[top:bottom, left:right], (160, 80))
    pts = order_points(rec["vertices"])
    rec["target"] = ((pts-[left, top]) / [right-left, bottom-top]).clip(0, 1).flatten().tolist()
    return crop


def main():
    with ARCHIVE.open("rb") as f:
        if ARCHIVE.stat().st_size != SIZE or hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Archive integrity check failed")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(2026)
    previous = {}
    for line in (DEMO / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not row["augmented"]:
            previous[row["digest"]] = row["split"]
    extra = {digest(p.read_bytes()) for p in (DEMO/"extra"/"difficulty").glob("*.jpg")}
    with zipfile.ZipFile(DOWNLOAD / "ccpd_test_1k.zip") as z:
        test = {digest(z.read(i)) for i in z.infolist() if i.filename.endswith(".jpg")}
    seen, removed, splits, subsets = set(), Counter(), Counter(), Counter()
    for folder in ("images", "preview", "models"):
        (OUT/folder).mkdir(parents=True, exist_ok=True)
    with (OUT/"crops.bin").open("wb") as crops, (OUT/"meta.jsonl").open("w", encoding="utf-8") as meta:
        for i, (name, data) in enumerate(entries(), 1):
            key = digest(data)
            if key in seen:
                removed["duplicate"] += 1
                continue
            seen.add(key)
            try:
                r = parse_ccpd_name(name)
                if len(r["text"]) not in (7, 8):
                    raise ValueError()
            except (ValueError, IndexError):
                removed["bad_label"] += 1
                continue
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                removed["unreadable"] += 1
                continue
            h, w = image.shape[:2]
            x, y, X, Y = r["bbox"]
            if min(w-1, X)-x < 16 or min(h-1, Y)-y < 8:
                removed["bad_box"] += 1
                continue
            r["bbox"] = [x, y, min(w-1, X), min(h-1, Y)]
            old = previous.get(key)
            if key in test or key in extra or old == "test":
                split = "test"
            elif old:
                split = old
            else:
                split = "test" if int(key[:8], 16)%20 == 0 else ("val" if int(key[:8], 16)%20 == 1 else "train")
            path = OUT/"images"/f"{i:06}.jpg"
            if split != "train":
                path.write_bytes(data)
            plate = warp_plate(image, r["vertices"], size=(160, 48))
            r.update(id=f"{i:06}", split=split, digest=key, augmented=False, image=path.as_posix() if split!="train" else "",
                     archive_name=name, subset_name=SUBSET_NAME.get(r["subset"], r["subset"]),
                     luma=round(float(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY).mean()), 2),
                     official=key in test, old_split=old, difficult=key in extra and not old)
            if split != "test":
                r["index"] = crops.tell() // (160*80*3)
                crops.write(make_crop(image, r).tobytes())
            splits[split] += 1
            subsets[r["subset_name"]] += 1
            if split == "train" and splits[split] <= 4:
                for prefix, pic in [("before", image), ("after", augment(image, rng)), ("warp", plate)]:
                    imwrite(OUT/"preview"/f"{prefix}_{splits[split]}.jpg", pic)
            meta.write(json.dumps(r, ensure_ascii=False)+"\n")
            if i % 1000 == 0:
                crops.flush()
                meta.flush()
                print(i, dict(splits), flush=True)
    if i != 98459:
        raise ValueError("Unexpected entry count")
    report = dict(source="zenitsu09/ccpd-100k-yolo", raw=i, clean=sum(splits.values()), splits=splits,
                  by_subset=subsets, removed=removed, removed_total=sum(removed.values()), augmented=0,
                  note="训练时在线增强，未额外保存增强副本", sha256=SHA)
    (OUT/"preprocess_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
