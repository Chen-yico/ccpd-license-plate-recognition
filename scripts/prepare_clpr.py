"""Read the original LMDB files without modifying them. Keep plates disjoint across splits."""
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter

import cv2
import lmdb
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lpr.ccpd import PROVINCES, CHARS, LETTERS, ADS
from lpr.paths import FULL_TARGET, ROOT

OUT = FULL_TARGET / "clpr"


def supported(text):
    return (len(text) in (7,8) and text[0] in PROVINCES and text[1] in LETTERS
            and all(c in ADS for c in text[2:]))


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    old_train, old_eval = set(), set()
    with (FULL_TARGET/"meta.jsonl").open(encoding="utf8") as f:
        for r in map(json.loads,f):
            (old_train if r["split"]=="train" else old_eval).add(r["text"])
    for r in json.loads((FULL_TARGET/"yellow/rows.json").read_text(encoding="utf8")):
        (old_train if r["split"]=="train" else old_eval).update(p["text"] for p in r["labels"])
    reserved, seen = set(), set()
    counts = {k:Counter() for k in ("train","dev","test")}
    skipped = Counter()
    with (OUT/"gray.bin").open("wb") as images,(OUT/"records.csv").open("w",encoding="utf8") as records:
        for folder in ("val","train"):
            path, = (ROOT/"data/clpr_lmdb"/folder).glob("*.mdb")
            with lmdb.open(str(path),subdir=False,lock=False,readonly=True) as db,db.begin() as tx:
                for i in range(1,int(tx.get(b"num-samples"))+1):
                    label = tx.get(f"label-{i:09}".encode()).decode().strip()
                    if not supported(label):
                        skipped["unsupported"]+=1
                        continue
                    if folder=="val":
                        reserved.add(label)
                        if label in old_train:
                            skipped["previous_train"]+=1
                            continue
                        split = "dev" if hashlib.sha256(label.encode()).digest()[0]<48 else "test"
                    else:
                        if label in reserved or label in old_eval:
                            skipped["reserved"]+=1
                            continue
                        split="train"
                    raw = tx.get(f"image-{i:09}".encode())
                    im = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                    if im is None:
                        skipped["unreadable"]+=1
                        continue
                    gray = cv2.cvtColor(cv2.resize(im,(160,48)),cv2.COLOR_BGR2GRAY)
                    digest = hashlib.sha256(gray).digest()
                    if digest in seen:
                        skipped["duplicate"]+=1
                        continue
                    seen.add(digest)
                    images.write(gray.tobytes())
                    records.write(f"{split},{i},{label}\n")
                    counts[split][label[0]]+=1
                    if i%50000==0:
                        print(folder,i,flush=True)
    for k,c in counts.items():
        print(k,sum(c.values()),len(c),min(c.values()),max(c.values()))
    print(skipped)
    (OUT/"counts.json").write_text(json.dumps(dict(counts=counts,skipped=skipped),ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
