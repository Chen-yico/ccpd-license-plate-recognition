"""Evaluate the CLPR holdout and compare identical scene detections with/without CLPR."""
import csv
import json
from collections import defaultdict

import cv2
import numpy as np
import torch
from train_clpr import dataset, decode, OUT, FULL_TARGET, PROVINCES
from prepare_clpr import supported, ROOT
from lpr.plate_cnn import load_balanced, combine_logits
from lpr.engine import PlateSystem
from lpr.io_utils import imread
from lpr.metrics import iou_box


@torch.inference_mode()
def crops():
    images,truth,splits=dataset()
    ids=np.flatnonzero(splits=="test")
    old=load_balanced(FULL_TARGET/"models/plate_cnn.pt","cuda")
    new=load_balanced(OUT/"clpr.pt","cuda")
    results=defaultdict(list)
    for batch in np.array_split(ids,len(ids)//128+1):
        x=torch.from_numpy(images[batch]).cuda()[:,None].float()/255
        a,b=old(x),new(x)
        # Compare the networks on the same unenhanced crops, without any detector or auxiliary OCR.
        for key,logits in [("combined",combine_logits(a,b)),("original",a),("balanced",b)]:
            results[key].append(decode(logits)==truth[batch])
    metrics={}
    for key,hits in results.items():
        hits=torch.cat(hits)
        exact=hits.all(1)
        per={}
        for i,p in enumerate(PROVINCES):
            mask=truth[ids,0]==i
            per[p]=dict(total=int(mask.sum()),correct=int(exact[mask].sum()),first=int(hits[mask,0].sum()))
        metrics[key]=dict(total=len(ids),correct=int(exact.sum()),first=int(hits[:,0].sum()),
                          macro=float(np.mean([s["correct"]/s["total"] for s in per.values()])))
        print(key,metrics[key],flush=True)
        metrics[key]["provinces"]=per
    (OUT/"crops.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf8")


def scenes():
    system=PlateSystem(FULL_TARGET)
    net=load_balanced(OUT/"clpr.pt","cpu")
    assert net is not None and system.yellow is not None
    cache={r["digest"]:r["yolov8_crnn"][0] for r in
           map(json.loads,(FULL_TARGET/"baseline.jsonl").read_text().splitlines())}
    counts=defaultdict(lambda:dict(total=0,before=0,after=0,gained=0,lost=0,first_before=0,first_after=0))
    def compare(im,boxes,labels,groups):
        boxes=system.yellow.detect(im,boxes,system.yolo)
        remaining=list(boxes)
        for label in labels:
            s=label["text"]
            match=next((b for b in remaining if iou_box(label["bbox"],b)>=.5),None)
            a=b=""
            if match:
                remaining.remove(match)
                system.ocr.balanced=system.yellow.balanced=None
                a=system._recognize(im,[match],True)[0][0]["text"]
                system.ocr.balanced=system.yellow.balanced=net
                b=system._recognize(im,[match],True)[0][0]["text"]
            for key in groups:
                stat=counts[key]
                stat["total"]+=1
                stat["before"]+=int(a==s)
                stat["after"]+=int(b==s)
                stat["gained"]+=int(a!=s and b==s)
                stat["lost"]+=int(a==s and b!=s)
                stat["first_before"]+=int(a[:1]==s[0])
                stat["first_after"]+=int(b[:1]==s[0])
    for row in json.loads((FULL_TARGET/"yellow/rows.json").read_text(encoding="utf8")):
        if row["split"]=="train":
            continue
        im=imread(row["image"])
        compare(im,system.yolo.detect(im),row["labels"],["yellow","yellow_"+row["split"]])
    print(counts["yellow"],flush=True)
    with (FULL_TARGET/"meta.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads,f):
            if row["split"]!="test" or row["digest"] not in cache:
                continue
            keys=["all",row["subset"],"wan" if row["text"][0]=="皖" else "other"]
            if row["luma"]<55:
                keys.append("dark")
            compare(imread(row["image"]),cache[row["digest"]],[row],keys)
            if counts["all"]["total"]%1000==0:
                print(counts["all"],counts["other"],flush=True)
    print(counts["all"],counts["other"],flush=True)
    path=ROOT/"data/CLPD/CLPD.csv"
    if path.is_file():
        with (OUT/"records.csv").open(encoding="utf8") as f:
            seen={label for split,i,label in csv.reader(f) if split!="test"}
        with (FULL_TARGET/"meta.jsonl").open(encoding="utf8") as f:
            seen.update(row["text"] for row in map(json.loads,f) if row["split"]!="test")
        for row in json.loads((FULL_TARGET/"yellow/rows.json").read_text(encoding="utf8")):
            seen.update(r["text"] for r in row["labels"])
        with path.open(encoding="gbk") as f:
            for row in csv.DictReader(f):
                gt=row["label"].strip()
                if not supported(gt) or gt in seen:
                    continue
                xs=[int(row[f"x{i}"]) for i in range(1,5)]
                ys=[int(row[f"y{i}"]) for i in range(1,5)]
                label=dict(text=gt,bbox=[min(xs),min(ys),max(xs),max(ys)])
                im=imread(path.parent/row["path"])
                compare(im,system.yolo.detect(im),[label],["clpd","clpd_"+gt[0]])
        print("CLPD",counts["clpd"],flush=True)
    (OUT/"scenes.json").write_text(json.dumps(counts,indent=2))


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    crops()
    scenes()
