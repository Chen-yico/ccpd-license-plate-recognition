"""Build a balanced, train-only OCR dataset and fit the first-character classifier."""
import csv
import json
import random
from collections import defaultdict, Counter
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from yellow_data import OUT, FULL_TARGET, PROVINCES, imread
from train_yellow import synthetic
from lpr.vision import warp_plate
from lpr.province import ProvinceNet

DEST = FULL_TARGET/"balanced"
N = 512


def build():
    DEST.mkdir(exist_ok=True)
    pool = defaultdict(list)
    val = []
    raw = np.memmap(FULL_TARGET/"crops.bin",dtype=np.uint8,mode="r").reshape(-1,80,160,3)
    with (FULL_TARGET/"meta.jsonl").open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"]=="test":
                continue
            p = r["text"][0]
            if r["split"]=="train" and len(pool[p])>=480:
                continue
            pts = np.float32(r["target"]).reshape(4,2)*[159,79]
            plate = warp_plate(raw[r["index"]],pts,size=(160,48))
            gray = cv2.cvtColor(plate,cv2.COLOR_BGR2GRAY)
            if r["split"]=="train":
                pool[p].append((gray,r["text"],"ccpd/"+r["id"]))
            else:
                val.append((gray,p,"ccpd"))
    for row in json.loads((OUT/"rows.json").read_text(encoding="utf8")):
        if row["split"]=="extra":
            continue
        im = imread(row["image"])
        for r in row["labels"]:
            gray = 255-cv2.cvtColor(warp_plate(im,r["points"],size=(160,48)),cv2.COLOR_BGR2GRAY)
            p = r["text"][0]
            if row["split"]=="train":
                pool[p].append((gray,r["text"],"yellow/"+row["digest"]))
            else:
                val.append((gray,p,"yellow"))
    images,labels = [],[]
    stats = {}
    with (DEST/"labels.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index","province","text","kind","source"])
        for k,p in enumerate(PROVINCES):
            choices = pool[p]
            random.shuffle(choices)
            real_n = min(448,len(choices))
            aug_n = min(448-real_n,real_n*15)
            stats[p] = dict(real=real_n,augmented=aug_n,synthetic=N-real_n-aug_n)
            gen = synthetic(N-real_n-aug_n,province=p)
            for i in range(N):
                if i<real_n:
                    gray,text,source = choices[i]
                    kind = "real"
                elif i<real_n+aug_n:
                    gray,text,source = choices[i%real_n]
                    kind = "augmented"
                else:
                    gray,text = next(gen)
                    source,kind = "simhei","synthetic"
                if kind!="real":
                    mat = cv2.getRotationMatrix2D((18,24),random.uniform(-5,5),random.uniform(.92,1.08))
                    mat[:,2]+=np.random.uniform(-2,2,2)
                    gray = cv2.warpAffine(gray,mat,(160,48),borderMode=cv2.BORDER_REPLICATE)
                    gray = cv2.GaussianBlur(gray,(5,5),random.uniform(.2,1.2))
                    gray = np.clip(gray.astype(float)*random.uniform(.55,1.1)+np.random.normal(0,4,gray.shape),0,255).astype("uint8")
                writer.writerow([len(images),p,text,kind,source])
                images.append(gray)
                labels.append(k)
    (DEST/"counts.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf8")
    np.savez_compressed(DEST/"plates.npz",images=np.stack(images),labels=labels,provinces=PROVINCES)
    print(len(images),Counter(labels))
    return images,labels,val


def train():
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    cv2.setNumThreads(1)
    images,labels,val = build()
    def tensor(arr):
        return torch.tensor(np.stack(arr)[:,:,:28].copy(),device="cuda").float()[:,None]/255
    x,y = tensor(images),torch.tensor(labels,device="cuda")
    vx = tensor([v[0] for v in val])
    vy = torch.tensor([PROVINCES.index(v[1]) for v in val],device="cuda")
    net = ProvinceNet().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,24)
    best = -1
    for epoch in range(24):
        net.train()
        for ix in torch.randperm(len(y),device="cuda").split(192):
            batch = x[ix]
            theta = torch.eye(2,3,device=x.device).repeat(len(ix),1,1)
            theta += (torch.rand_like(theta)*2-1)*theta.new_tensor([[.12,.18,.17],[.07,.19,.15]])
            batch = F.grid_sample(batch,F.affine_grid(theta,batch.shape,align_corners=False),
                                  padding_mode="border",align_corners=False)
            batch = torch.lerp(batch,F.avg_pool2d(batch,3,1,1),torch.rand(len(ix),1,1,1,device=x.device)*.9)
            batch = batch+torch.randn_like(batch)*.025
            batch = torch.where(torch.rand(len(ix),1,1,1,device=x.device)<.18,1-batch,batch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss = F.cross_entropy(net(batch),y[ix],label_smoothing=.025)
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(b).argmax(1) for b in vx.split(192)])
            hits = (pred==vy).float()
            score = torch.stack([hits[vy==i].mean() for i in vy.unique()]).mean().item()
            print(epoch+1,"macro",round(score,4),"overall",round(hits.mean().item(),4))
            if score>best:
                best = score
                torch.save(net.state_dict(),DEST/"province.pt")


if __name__=="__main__":
    train()
