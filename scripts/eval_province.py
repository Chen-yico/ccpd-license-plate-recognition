"""Paired comparison of the first-character correction on the original test boxes."""
import json
from collections import defaultdict
import torch
import cv2
from yellow_data import FULL_TARGET, imread
from lpr.plate_cnn import ContextOCR
from lpr.metrics import iou_box


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    ocr = ContextOCR(FULL_TARGET/"models")
    net = ocr.province
    if net is None:
        raise RuntimeError("Missing province.pt")
    cache = {r["digest"]:r["yolov8_crnn"][0] for r in
             map(json.loads,(FULL_TARGET/"baseline.jsonl").read_text().splitlines())}
    stats = defaultdict(lambda:dict(total=0,first_before=0,first_after=0,before=0,after=0,gained=0,lost=0))
    with (FULL_TARGET/"meta.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads,f):
            if row["digest"] not in cache or row["split"]!="test":
                continue
            box = next((b for b in cache[row["digest"]] if iou_box(b,row["bbox"])>=.5),None)
            gt = row["text"]
            before = after = ""
            if box:
                im = imread(row["image"])
                ocr.province = None
                before = ocr.read_from_scene(im,box)[0]
                ocr.province = net
                after = ocr.read_from_scene(im,box)[0]
            for key in ("all", "other" if gt[0]!="皖" else "皖", "province_"+gt[0]):
                s = stats[key]
                s["total"]+=1
                s["first_before"]+=int(before[:1]==gt[0])
                s["first_after"]+=int(after[:1]==gt[0])
                s["before"]+=int(before==gt)
                s["after"]+=int(after==gt)
                s["gained"]+=int(after==gt and before!=gt)
                s["lost"]+=int(before==gt and after!=gt)
            if stats["all"]["total"]%1000==0:
                print(stats["all"],stats["other"],flush=True)
    print(stats["all"],stats["other"])
    (FULL_TARGET/"balanced/comparison.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
