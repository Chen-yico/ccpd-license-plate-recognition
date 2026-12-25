"""用检测框内的角点回归做车牌透视矫正。CCPD 标注含四点坐标，适合作为监督。"""
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from lpr.io_utils import imread
from lpr.vision import order_points, warp_plate

IN_W, IN_H = 160, 80


class CornerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 8)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(256, 8),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.head(self.features(x))


def expand_box(box, width, height, margin=0.18):
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x1 = max(0.0, x1 - bw * margin)
    y1 = max(0.0, y1 - bh * margin)
    x2 = min(float(width - 1), x2 + bw * margin)
    y2 = min(float(height - 1), y2 + bh * margin)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, x2, y2


def crop_tensor(image, box):
    height, width = image.shape[:2]
    expanded = expand_box(box, width, height)
    if expanded is None:
        return None, None
    x1, y1, x2, y2 = expanded
    crop = image[int(y1) : int(y2) + 1, int(x1) : int(x2) + 1]
    if crop.size == 0:
        return None, None
    resized = cv2.resize(crop, (IN_W, IN_H))
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
    return tensor, expanded


def vertices_to_target(vertices, expanded):
    x1, y1, x2, y2 = expanded
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pts = order_points(vertices)
    rel = []
    for x, y in pts:
        rel.append(np.clip((x - x1) / bw, 0.0, 1.0))
        rel.append(np.clip((y - y1) / bh, 0.0, 1.0))
    return np.asarray(rel, dtype=np.float32)


def target_to_vertices(pred, expanded):
    x1, y1, x2, y2 = expanded
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pts = []
    for i in range(4):
        pts.append([x1 + float(pred[2 * i]) * bw, y1 + float(pred[2 * i + 1]) * bh])
    return order_points(pts)


def jitter_box(box, rng, width, height):
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x1 += rng.uniform(-0.08, 0.08) * bw
    x2 += rng.uniform(-0.08, 0.08) * bw
    y1 += rng.uniform(-0.10, 0.10) * bh
    y2 += rng.uniform(-0.10, 0.10) * bh
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1 = max(0.0, min(width - 2.0, x1))
    y1 = max(0.0, min(height - 2.0, y1))
    x2 = max(x1 + 8.0, min(float(width - 1), x2))
    y2 = max(y1 + 8.0, min(float(height - 1), y2))
    return [x1, y1, x2, y2]


class CornerPredictor:
    def __init__(self, path):
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        self.net = CornerNet()
        self.net.load_state_dict(ckpt["state"])
        self.net.eval()

    @torch.no_grad()
    def predict(self, image, box):
        tensor, expanded = crop_tensor(image, box)
        if tensor is None:
            return None
        pred = self.net(tensor.unsqueeze(0).to(next(self.net.parameters()).device))[0].cpu().numpy()
        return target_to_vertices(pred, expanded)

    def warp(self, image, box, size=(220, 70)):
        quad = self.predict(image, box)
        if quad is None:
            return None
        try:
            return warp_plate(image, quad, size=size)
        except Exception:
            return None


def _collect(records, rng, jitter=False):
    xs, ys = [], []
    for rec in records:
        image = imread(rec["image"])
        if image is None:
            continue
        height, width = image.shape[:2]
        box = jitter_box(rec["bbox"], rng, width, height) if jitter else rec["bbox"]
        tensor, expanded = crop_tensor(image, box)
        if tensor is None:
            continue
        xs.append(tensor)
        ys.append(torch.from_numpy(vertices_to_target(rec["vertices"], expanded)))
    return xs, ys


def _corner_error(net, xs, ys):
    net.eval()
    n = len(xs)
    total = 0.0
    with torch.no_grad():
        for i in range(0, n, 64):
            pred = net(torch.stack(xs[i:i + 64]))
            total += float((pred - torch.stack(ys[i:i + 64])).abs().mean(1).sum())
    net.train()
    return total / max(1, n)


def train_corners(train_records, val_records, save_path, epochs=12, batch_size=64, lr=1e-3):
    rng = random.Random(2026)
    print("准备角点回归样本...")
    t0 = time.perf_counter()
    train_x, train_y = _collect(train_records, rng, jitter=True)
    val_x, val_y = _collect(val_records, rng, jitter=False)
    print(f"角点样本 train={len(train_x)} val={len(val_x)}")
    net = CornerNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()
    best_err, best_state = 1e9, None
    for epoch in range(1, epochs + 1):
        net.train()
        order = list(range(len(train_x)))
        rng.shuffle(order)
        total, steps = 0.0, 0
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            xb = torch.stack([train_x[i] for i in ids])
            yb = torch.stack([train_y[i] for i in ids])
            loss = loss_fn(net(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
        err = _corner_error(net, val_x, val_y)
        print(f"CornerNet epoch {epoch}/{epochs} loss={total / max(1, steps):.4f} val_mae={err:.4f}")
        if err < best_err:
            best_err = err
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch in (6, 9):
            for group in opt.param_groups:
                group["lr"] *= 0.4
    if best_state:
        net.load_state_dict(best_state)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict()}, save_path)
    elapsed = time.perf_counter() - t0
    print(f"CornerNet 完成，用时 {elapsed:.1f}s，验证平均绝对误差 {best_err:.4f}")
    return {"train_seconds": elapsed, "val_mae": best_err, "train_samples": len(train_x), "epochs": epochs}
