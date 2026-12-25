"""Train the rectifier and whole-plate recognizer on CUDA, reusing both detectors."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpr.ccpd import CHARS
from lpr.corners import CornerNet
from lpr.paths import FULL_TARGET as ROOT, PROCESSED_TARGET as DEMO
from lpr.plate_cnn import BLANK, PlateCNN


def load(limit):
    if not limit and not (ROOT/"preprocess_report.json").exists():
        raise RuntimeError("Wait for full ZIP verification")
    rows = []
    with (ROOT/"meta.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                break
            r = json.loads(line)
            if limit and int(r["id"]) > limit:
                break
            if r["split"] != "test":
                rows.append(r)
    n = len(rows)
    raw = np.memmap(ROOT/"crops.bin", dtype=np.uint8, mode="c", shape=(n,80,160,3))
    assert all(i==r["index"] for i,r in enumerate(rows))
    target = torch.tensor([r["target"] for r in rows], device="cuda", dtype=torch.float32)
    labels = torch.tensor([[CHARS.index(c) for c in r["text"]] + [BLANK]*(8-len(r["text"])) for r in rows], device="cuda")
    train = [i for i,r in enumerate(rows) if r["split"]=="train"]
    hard = [i for i in train if rows[i]["subset"] in ("ccpd_db","ccpd_blur") or rows[i]["luma"] < 55]
    val = [i for i,r in enumerate(rows) if r["split"]=="val"]
    print("train, extra difficult, val",len(train),len(hard),len(val))
    return raw, target, labels, np.array(train+hard), np.array(val)


def warp(images, points):
    # Inverse homography from unit square to the predicted quadrilateral.
    p = points.view(-1,4,2)
    a,b,c,d = p.unbind(1)
    diff = torch.stack([b-c,d-c],2)
    gh = torch.linalg.solve_ex(diff,(a-b+c-d).unsqueeze(2))[0].nan_to_num().clamp(-.7,.7)
    g,h = gh.unbind(1)
    u = torch.linspace(0,1,160,device="cuda").view(1,1,-1,1)
    v = torch.linspace(0,1,48,device="cuda").view(1,-1,1,1)
    grid = (a[:,None,None] + ((1+g)*b-a)[:,None,None]*u + ((1+h)*d-a)[:,None,None]*v)
    grid = grid / (1+g[:,None,None]*u+h[:,None,None]*v).clamp_min(.1)
    gray = images[:,0:1]*.114 + images[:,1:2]*.587 + images[:,2:3]*.299
    return F.grid_sample(gray,grid*2-1,align_corners=True,padding_mode="border")


def augment(x):
    def rand():
        return torch.rand((len(x),1,1,1),device=x.device)
    blurred = F.avg_pool2d(x,(3,5),1,(1,2),count_include_pad=False)
    x = torch.lerp(x,blurred,rand()*(rand()<.3))
    x = x.clamp(0,1).pow(.75+rand()*1.1)*(.45+rand()*.85)
    return (x+torch.randn_like(x)*rand()*.025).clamp(0,1)


def train(args):
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(2026)
    print(torch.__version__,torch.cuda.get_device_name(0))
    folder = ROOT/(f"trial_{args.limit}" if args.limit else "models")
    folder.mkdir(exist_ok=True)
    raw, target, labels, train_ids, val_ids = load(args.limit)
    corner = CornerNet().cuda()
    plate = PlateCNN().cuda()
    for name, net, epochs in [("corners",corner,args.corners), ("plate_cnn",plate,args.epochs)]:
        is_corner = name=="corners"
        start = time.perf_counter()
        if args.warm:
            state = torch.load(ROOT/f"trial_{args.warm}"/(name+".pt"),map_location="cpu",weights_only=True)
            net.load_state_dict(state["state"] if is_corner else state)
        opt = torch.optim.AdamW(net.parameters(),lr=.001 if is_corner else .002, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0001)
        best = -float("inf")
        for epoch in range(epochs):
            net.train()
            for training,indices in [(True,rng.permutation(train_ids)),(False,val_ids)]:
                net.train(training)
                hits = torch.zeros((),device="cuda")
                losses = torch.zeros((),device="cuda")
                for start_idx in range(0,len(indices),args.batch):
                    ix = indices[start_idx:start_idx+args.batch]
                    x = torch.from_numpy(raw[ix]).cuda().permute(0,3,1,2).float()/255
                    ids = torch.as_tensor(ix,device="cuda")
                    pts = target[ids]
                    if is_corner and training:
                        shift = torch.rand(len(ix),1,2,device="cuda")*.10-.05
                        pts = (pts.view(-1,4,2)+shift).flatten(1).clamp(0,1)
                        affine = torch.eye(2,3,device="cuda").repeat(len(ix),1,1)
                        affine[:,:,2] = -2*shift[:,0]
                        x = F.grid_sample(x,F.affine_grid(affine,x.size(),align_corners=False),align_corners=False,padding_mode="border")
                    if not is_corner:
                        with torch.no_grad():
                            predicted = corner(x*2-1)
                            if training:
                                predicted = torch.where(torch.rand(len(ix),1,device="cuda")<.55,pts,predicted)
                                predicted += torch.randn_like(predicted)*.009
                            x = warp(x,predicted)
                            if training:
                                x = augment(x)
                    with torch.set_grad_enabled(training), torch.autocast("cuda",dtype=torch.bfloat16):
                        pred = net(x*2-1 if is_corner else x)
                        if is_corner:
                            loss = F.smooth_l1_loss(pred,pts,beta=.025)
                            hits -= (pred.detach()-pts).abs().mean(1).sum()
                        else:
                            loss = F.cross_entropy(pred.flatten(0,1),labels[ids].flatten())
                            hits += (pred.detach().argmax(2)==labels[ids]).all(1).sum()
                    losses += loss.detach()*len(ix)
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                score = float(hits)/len(indices)
                print(name,epoch+1,"train" if training else "val",round(float(losses)/len(indices),5),
                      "MAE" if is_corner else "exact",round(abs(score),5),round(time.perf_counter()-start,1),"s")
            schedule.step()
            if score > best:
                best = score
                torch.save({"state":net.state_dict()} if is_corner else net.state_dict(), folder/(name+".pt"))
        state = torch.load(folder/(name+".pt"),weights_only=True)
        net.load_state_dict(state["state"] if is_corner else state)
        net.eval()
        info = {"train_seconds":time.perf_counter()-start,"epochs":epochs,"train_samples":len(train_ids),
                "val_mae" if is_corner else "val_exact_accuracy":abs(best),"device":torch.cuda.get_device_name(0)}
        (folder/(name+".json")).write_text(json.dumps(info,indent=2))
    for file in ["yolov8n_plate.pt","hog_svm.joblib","yolov8n_plate.json","hog_svm.json"]:
        shutil.copyfile(DEMO/"models"/file,folder/file)
    manifest = json.loads((DEMO/"models"/"manifest.json").read_text())
    manifest.update(recognizer="PlateCNN", warm=args.warm, source="zenitsu09/ccpd-100k-yolo")
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--warm", type=int, default=0)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--corners", type=int, default=12)
    train(parser.parse_args())
