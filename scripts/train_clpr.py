"""Fine tune the whole plate classifier using an equal number per province each epoch."""
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from prepare_clpr import OUT, CHARS, LETTERS, PROVINCES, FULL_TARGET
from lpr.plate_cnn import PlateCNN, BLANK


def dataset():
    rows = [s.split(",") for s in (OUT/"records.csv").read_text(encoding="utf8").splitlines()]
    images = np.memmap(OUT/"gray.bin",dtype="uint8",mode="r").reshape(-1,48,160)
    assert len(images)==len(rows)
    labels = torch.tensor([[CHARS.index(c) for c in t]+[BLANK]*(8-len(t)) for _,_,t in rows],device="cuda")
    return images,labels,np.array([r[0] for r in rows])


def decode(logits):
    n=len(PROVINCES)
    logits[:,0,n:] = -torch.inf
    logits[:,1:,:n] = -torch.inf
    logits[:,1,n+len(LETTERS):] = -torch.inf
    logits[:,:7,BLANK] = -torch.inf
    return logits.argmax(2)


def augment(x):
    n=len(x)
    def rand():
        return torch.rand(n,1,1,1,device=x.device)
    theta=torch.eye(2,3,device=x.device).repeat(n,1,1)
    theta+=(torch.rand_like(theta)*2-1)*theta.new_tensor([[.05,.035,.04],[.12,.15,.11]])
    x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),padding_mode="border",align_corners=False)
    blur=F.avg_pool2d(x,(3,5),1,(1,2),count_include_pad=False)
    x=torch.lerp(x,blur,rand()*(rand()<.32))
    x=torch.where(rand()<.08,1-x,x)
    return (x.clamp(0,1).pow(.72+rand()*.95)*(.55+rand()*.65)+torch.randn_like(x)*rand()*.024).clamp(0,1)


def train(epochs=8,batch=192):
    torch.manual_seed(2026)
    rng=np.random.default_rng(2026)
    torch.set_float32_matmul_precision("high")
    images,y,split=dataset()
    prov=y[:,0].cpu().numpy()
    pools=[np.flatnonzero((split=="train")&(prov==i)) for i in range(len(PROVINCES))]
    count=min(map(len,pools))
    dev=np.flatnonzero(split=="dev")
    assert count>0 and all(np.any(prov[dev]==i) for i in range(len(PROVINCES)))
    net=PlateCNN().cuda()
    net.load_state_dict(torch.load(FULL_TARGET/"models/plate_cnn.pt",map_location="cpu",weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00006)
    start=time.perf_counter()
    history=[]
    best=-1
    print(torch.cuda.get_device_name(),count,"per province",count*len(pools),"per epoch",flush=True)
    for epoch in range(epochs):
        ids=rng.permutation(np.concatenate([rng.choice(pool,count,replace=False) for pool in pools]))
        net.train()
        for i in range(0,len(ids),batch):
            ix=ids[i:i+batch]
            x=torch.from_numpy(images[ix]).cuda()[:,None].float()/255
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=F.cross_entropy(net(augment(x)).flatten(0,1),y[ix].flatten())
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            pred=torch.cat([decode(net(torch.from_numpy(images[ix]).cuda()[:,None].float()/255))
                            for ix in np.array_split(dev,1+len(dev)//batch)])
            hits=(pred==y[dev]).all(1).float()
            macro=torch.stack([hits[y[dev,0]==i].mean() for i in range(len(pools))]).mean().item()
        record=dict(epoch=epoch+1,exact=hits.mean().item(),macro=macro,seconds=time.perf_counter()-start)
        history.append(record)
        print(record,flush=True)
        if macro>best:
            best=macro
            torch.save(net.state_dict(),OUT/"clpr.pt")
        (OUT/"history.json").write_text(json.dumps(dict(device=torch.cuda.get_device_name(),per_province=count,
                                                   history=history),indent=2))


if __name__=="__main__":
    train()
