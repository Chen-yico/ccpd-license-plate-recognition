"""Fine tune an independent seven-character OCR on inverted yellow plate crops."""
import json
import random
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from yellow_data import OUT, FULL_TARGET, CHARS, PROVINCES, LETTERS, imread
from lpr.plate_cnn import PlateCNN
from lpr.vision import warp_plate
from lpr.paths import FONT_PATH
from PIL import Image, ImageDraw, ImageFont


def samples():
    data = {"train": [], "val": []}
    for row in json.loads((OUT/"rows.json").read_text(encoding="utf8")):
        if row["split"] not in data:
            continue
        im = imread(row["image"])
        for label in row["labels"]:
            plate = warp_plate(im,label["points"],size=(160,48))
            gray = 255-cv2.cvtColor(plate,cv2.COLOR_BGR2GRAY)
            if gray.std()>8:
                data[row["split"]].append((gray,label["text"]))
    return data


def synthetic(count, province=None):
    font = ImageFont.truetype(str(FONT_PATH),64)
    glyphs = {}
    for c in CHARS:
        buf = Image.new("L",(96,96))
        ImageDraw.Draw(buf).text((5,5),c,font=font,fill=255)
        glyphs[c] = np.array(buf.crop(buf.getbbox()))
    for _ in range(count):
        plate = np.zeros((48,160),np.uint8)
        text = (province or random.choice(PROVINCES))+random.choice(LETTERS)+"".join(random.choices(CHARS[len(PROVINCES):],k=5))
        for x,c in zip([13,34,60,81,102,123,144],text):
            w,h = random.randint(14,18),random.randint(29,36)
            y = (48-h)//2+random.randint(-1,1)
            plate[y:y+h,x-w//2:x-w//2+w] = cv2.resize(glyphs[c],(w,h))
        cv2.circle(plate,(47,24),2,255,-1)
        cv2.rectangle(plate,(1,1),(158,46),200,1)
        yield cv2.dilate(plate,np.ones((2,2),np.uint8)),text


def tensors(pairs):
    x = torch.tensor(np.stack([im for im,_ in pairs]),device="cuda").float()[:,None]/255
    y = torch.tensor([[CHARS.index(c) for c in t] for _,t in pairs],device="cuda")
    return x,y


def augment(x,y):
    # Exchange character strips to avoid memorizing province/letter combinations.
    n = len(x)
    swap = torch.rand(n,7,device=x.device)<.30
    swap[::3] = False
    widths = [24,23,24,21,21,21,26]
    cols = torch.tensor(np.repeat(np.arange(7),widths),device=x.device,dtype=torch.long)
    x = torch.where(swap[:,None,None,cols],x.roll(1,0),x)
    y = torch.where(swap,y.roll(1,0),y)
    theta = torch.eye(2,3,device=x.device).repeat(n,1,1)
    theta += (torch.rand_like(theta)*2-1)*theta.new_tensor([[.075,.045,.055],[.14,.2,.14]])
    x = F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),padding_mode="border",align_corners=False)
    x = torch.lerp(x,F.avg_pool2d(x,3,1,1),torch.rand(n,1,1,1,device=x.device)*.85)
    return x+torch.randn_like(x)*.035,y


def main():
    torch.manual_seed(42)
    random.seed(42)
    cv2.setNumThreads(1)
    data = samples()
    print("train, val",len(data["train"]),len(data["val"]))
    train,labels = tensors(data["train"]+list(synthetic(320)))
    val,truth = tensors(data["val"])
    net = PlateCNN().cuda()
    net.load_state_dict(torch.load(FULL_TARGET/"models/plate_cnn.pt",map_location="cpu",weights_only=True))
    opt = torch.optim.AdamW(net.parameters(),lr=.0006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,40)
    best = -1
    for epoch in range(40):
        net.train()
        for ids in torch.randperm(len(train)*3,device="cuda").split(64):
            ids = ids%len(train)
            x,y = augment(train[ids],labels[ids])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss = F.cross_entropy(net(x)[:,:7].flatten(0,1),y.flatten())
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            hits = torch.cat([net(x)[:,:7].argmax(2) for x in val.split(64)])==truth
            score = hits.all(1).sum().item()
            print(epoch+1,score,hits.float().mean(0).tolist())
            if score>best:
                best = score
                torch.save(net.state_dict(),OUT/"yellow_ocr.pt")


if __name__=="__main__":
    main()
