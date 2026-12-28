"""Compare the same YOLO + OCR pipeline with the optional yellow branch off/on."""
import json
from collections import defaultdict
import cv2
import torch
from yellow_data import OUT, FULL_TARGET, imread
from lpr.engine import PlateSystem
from lpr.metrics import iou_box


def evaluate():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    system = PlateSystem(FULL_TARGET)
    if system.yellow is None:
        raise RuntimeError("Install both yellow weights first")
    rows = json.loads((OUT/"rows.json").read_text(encoding="utf8"))
    rows = [r for r in rows if r["split"]!="train"]
    with (FULL_TARGET/"meta.jsonl").open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"]=="test" and row.get("old_split") not in ("train","val"):
                rows.append(dict(split="original",image=row["image"],labels=[row]))
                if len(rows)>=sum(1 for r in rows if r["split"]!="original")+300:
                    break
    counts = defaultdict(lambda:dict(total=0,det_before=0,det_after=0,before=0,after=0,
                                     gained=0,lost=0,false_before=0,false_after=0))
    yellow = system.yellow
    province = system.ocr.province
    for i,row in enumerate(rows):
        image = imread(row["image"])
        s = counts[row["split"]]
        old = system.yolo.detect(image)
        new = yellow.detect(image,old,system.yolo)
        hits = []
        for key,boxes,branch in [("before",old,None),("after",new,yellow)]:
            system.yellow = branch
            system.ocr.province = province if branch else None
            predictions = system._recognize(image,boxes,True)[0]
            correct = []
            for gt in row["labels"]:
                match = next((p for p in predictions if iou_box(gt["bbox"],p["bbox"])>=.5),None)
                if match:
                    predictions.remove(match)
                    s["det_"+key]+=1
                correct.append(match is not None and gt["text"]==match["text"])
            hits.append(correct)
            s[key]+=sum(correct)
            s["false_"+key]+=len(predictions)
        for a,b in zip(*hits):
            s["total"]+=1
            s["gained"]+=int(b and not a)
            s["lost"]+=int(a and not b)
        if i%100==0:
            print(i,row["split"],s,flush=True)
    print(dict(counts))
    (OUT/"comparison.json").write_text(json.dumps(counts,indent=2))


if __name__=="__main__":
    evaluate()
