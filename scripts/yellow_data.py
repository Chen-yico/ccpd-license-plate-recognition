"""Read the two yellow-plate annotation formats, keeping validation plates out of training."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from lpr.paths import ROOT, FULL_TARGET
from lpr.ccpd import CHARS, PROVINCES, LETTERS, parse_ccpd_name
from lpr.io_utils import imread

DATA = ROOT / "yellow"
OUT = FULL_TARGET / "yellow"


def records():
    for split in ("val", "train"):
        for line in (DATA/"yellow"/f"det_{split}.txt").read_text(encoding="utf-8-sig").splitlines():
            path, labels = line.split("\t")
            yield DATA/path, [(r["transcription"].replace("晥", "皖"), r["points"])
                              for r in json.loads(labels)], split
    for path in sorted((DATA/"CCPD_yellow").glob("*.jpg")):
        r = parse_ccpd_name(path.name)
        yield path, [(r["text"], r["vertices"])], "extra"


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    used, reserved = set(), set()
    rows = []
    for path, plates, split in records():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in used:
            continue
        used.add(digest)
        im = imread(path)
        if im is None:
            continue
        h,w = im.shape[:2]
        labels = []
        for text, pts in plates:
            pts = np.float32(pts)
            x,y = pts.min(0)
            X,Y = pts.max(0)
            if (len(text)!=7 or text[0] not in PROVINCES or text[1] not in LETTERS
                    or any(c not in CHARS for c in text) or X-x<15 or Y-y<7
                    or x<0 or y<0 or X>w or Y>h):
                continue
            labels.append(dict(text=text, points=pts.tolist(), bbox=[float(v) for v in (x,y,X,Y)]))
        if not labels:
            continue
        if split == "val":
            reserved.update(r["text"] for r in labels)
        elif split == "train" and any(r["text"] in reserved for r in labels):
            continue
        rows.append(dict(image=str(path), labels=labels, split=split, digest=digest))
    train_text = {r["text"] for row in rows if row["split"]=="train" for r in row["labels"]}
    rows = [row for row in rows if row["split"]!="extra" or not any(r["text"] in train_text for r in row["labels"])]
    (OUT/"rows.json").write_text(json.dumps(rows,ensure_ascii=False),encoding="utf8")
    for split in ("train","val","extra"):
        print(split,sum(r["split"]==split for r in rows))
    return rows


def train_detector(rows):
    from ultralytics import YOLO
    for split in ("train","val"):
        for sub in ("images","labels"):
            (OUT/sub/split).mkdir(parents=True,exist_ok=True)
    for row in rows:
        split = row["split"]
        if split == "extra":
            continue
        img = imread(row["image"])
        h,w = img.shape[:2]
        scale = min(1.,720/max(h,w))
        name = row["digest"]
        cv2.imencode(".jpg",cv2.resize(img,None,fx=scale,fy=scale))[1].tofile(OUT/"images"/split/(name+".jpg"))
        lines = []
        for r in row["labels"]:
            x,y,X,Y = r["bbox"]
            lines.append(f"0 {(X+x)/2/w} {(Y+y)/2/h} {(X-x)/w} {(Y-y)/h}")
        (OUT/"labels"/split/(name+".txt")).write_text("\n".join(lines))
    spec = OUT/"yellow.yaml"
    spec.write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames: [plate]\n",encoding="utf8")
    model = YOLO(str(FULL_TARGET/"models/yolov8n_plate.pt"))
    model.train(data=str(spec),device=0,workers=0,batch=12,imgsz=416,epochs=10,freeze=10,
                optimizer="AdamW",lr0=.001,amp=False,fliplr=0,mosaic=.4,close_mosaic=2,
                hsv_h=.01,hsv_s=.35,scale=.45,plots=False,project=str(OUT),name="det",exist_ok=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    train_detector(prepare())
