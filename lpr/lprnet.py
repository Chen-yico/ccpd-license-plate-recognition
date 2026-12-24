"""LPRNet 车牌序列识别。结构对齐 GitHub sirius-ai/LPRNet_Pytorch。"""
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from lpr.ccpd import CHARS
from lpr.io_utils import imread
from lpr.vision import rectify_plate, warp_plate


def _maybe_corners():
    try:
        from lpr.paths import data_root
        from lpr.corners import CornerPredictor

        path = data_root() / "models" / "corners.pt"
        if path.exists():
            return CornerPredictor(path)
    except Exception:
        return None
    return None

IMG_W, IMG_H = 94, 24
BLANK = len(CHARS)

# 官方预训练权重使用的字符表，末位 '-' 为 CTC blank
PRETRAIN_CHARS = list(
    "京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新"
    "0123456789ABCDEFGHJKLMNPQRSTUVWXYZIO-"
)


class SmallBasicBlock(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch_in, ch_out // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(),
            nn.Conv2d(ch_out // 4, ch_out, kernel_size=1),
        )

    def forward(self, x):
        return self.block(x)


class LPRNet(nn.Module):
    def __init__(self, class_num, dropout_rate=0.5):
        super().__init__()
        self.class_num = class_num
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 1, 1)),
            SmallBasicBlock(64, 128),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(2, 1, 2)),
            SmallBasicBlock(64, 256),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            SmallBasicBlock(256, 256),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(4, 1, 2)),
            nn.Dropout(dropout_rate),
            nn.Conv2d(64, 256, kernel_size=(1, 4), stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Conv2d(256, class_num, kernel_size=(13, 1), stride=1),
            nn.BatchNorm2d(class_num),
            nn.ReLU(),
        )
        self.container = nn.Sequential(
            nn.Conv2d(448 + class_num, class_num, kernel_size=(1, 1), stride=(1, 1)),
        )

    def forward(self, x):
        keep = []
        for i, layer in enumerate(self.backbone.children()):
            x = layer(x)
            if i in (2, 6, 13, 22):
                keep.append(x)
        context = []
        for i, feat in enumerate(keep):
            if i in (0, 1):
                feat = nn.AvgPool2d(kernel_size=5, stride=5)(feat)
            if i == 2:
                feat = nn.AvgPool2d(kernel_size=(4, 10), stride=(4, 2))(feat)
            power = torch.pow(feat, 2)
            mean = torch.mean(power)
            feat = torch.div(feat, mean)
            context.append(feat)
        x = torch.cat(context, 1)
        x = self.container(x)
        return torch.mean(x, dim=2)


def to_tensor(bgr):
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    image = cv2.resize(bgr, (IMG_W, IMG_H))
    arr = image.astype(np.float32)
    arr = (arr - 127.5) * 0.0078125
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)


def greedy_decode(logits, chars, blank):
    """logits: (C, T)"""
    prob = torch.softmax(logits, dim=0)
    index = prob.argmax(dim=0).tolist()
    confs = prob.max(dim=0).values.tolist()
    out, used, prev = [], [], None
    for idx, conf in zip(index, confs):
        if idx != blank and idx != prev:
            if 0 <= idx < len(chars):
                out.append(chars[idx])
                used.append(conf)
        prev = idx
    text = "".join(out)
    conf = float(sum(used) / len(used)) if used else 0.0
    return text, conf


def _encode(text, chars):
    table = {ch: i for i, ch in enumerate(chars)}
    ids = []
    for ch in text:
        if ch not in table:
            return None
        ids.append(table[ch])
    return ids


def _perspective_jitter(plate, rng):
    h, w = plate.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = src.copy()
    dst[:, 0] += rng.uniform(-0.04, 0.04) * w
    dst[:, 1] += rng.uniform(-0.06, 0.06) * h
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(plate, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _jitter(bgr, rng):
    out = bgr.astype(np.float32)
    out = out * rng.uniform(0.65, 1.35) + rng.uniform(-22, 22)
    if rng.random() < 0.4:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (k, k), 0).astype(np.float32)
    if rng.random() < 0.35:
        out += np.random.normal(0, rng.uniform(2, 10), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _plate_views(image, rec, corners=None):
    views = []
    try:
        views.append(warp_plate(image, rec["vertices"], size=(220, 70)))
    except Exception:
        pass
    if corners is not None:
        warped = corners.warp(image, rec["bbox"], size=(220, 70))
        if warped is not None:
            views.append(warped)
    x1, y1, x2, y2 = [int(v) for v in rec["bbox"]]
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 > 8 and y2 - y1 > 8:
        views.append(cv2.resize(image[y1:y2, x1:x2], (220, 70)))
    return views


class PlateOCR:
    def __init__(self, path):
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        self.chars = ckpt.get("chars", CHARS)
        self.blank = ckpt.get("blank", len(self.chars))
        class_num = ckpt.get("class_num", self.blank + 1)
        dropout = ckpt.get("dropout", 0.0)
        self.net = LPRNet(class_num=class_num, dropout_rate=dropout)
        self.net.load_state_dict(ckpt["state"])
        self.net.eval()
        self.corners = _maybe_corners()

    @torch.no_grad()
    def read(self, plate_bgr):
        if plate_bgr is None or plate_bgr.size == 0:
            return "", 0.0
        tensor = to_tensor(plate_bgr).unsqueeze(0)
        logits = self.net(tensor)[0]
        return greedy_decode(logits, self.chars, self.blank)

    def read_from_scene(self, image, box):
        views = []
        if self.corners is not None:
            warped = self.corners.warp(image, box, size=(220, 70))
            if warped is not None:
                views.append(warped)
        rectified = rectify_plate(image, box, size=(220, 70))
        if rectified is not None:
            views.append(rectified)
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            views.append(cv2.resize(image[y1:y2, x1:x2], (220, 70)))
        ranked = []
        for view in views:
            text, conf = self.read(view)
            length_bonus = 0.08 if len(text) in (7, 8) else 0.0
            ranked.append((conf + length_bonus, text, conf))
        if not ranked:
            return "", 0.0
        ranked.sort(reverse=True)
        return ranked[0][1], ranked[0][2]


def load_pretrained(path):
    net = LPRNet(class_num=len(PRETRAIN_CHARS), dropout_rate=0.0)
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state" in state:
        state = state["state"]
    net.load_state_dict(state)
    net.eval()
    return net


def _collect(records, rng, jitter=True):
    images, labels = [], []
    corners = _maybe_corners()
    for idx, rec in enumerate(records, start=1):
        image = imread(rec["image"])
        if image is None:
            continue
        encoded = _encode(rec["text"], CHARS)
        if not encoded:
            continue
        views = _plate_views(image, rec, corners=corners)
        try:
            warped = warp_plate(image, rec["vertices"], size=(220, 70))
            if jitter:
                views.append(_perspective_jitter(warped, rng))
        except Exception:
            pass
        for view in views:
            plate = _jitter(view, rng) if jitter else view
            images.append(to_tensor(plate))
            labels.append(encoded)
        if idx % 2000 == 0:
            print(f"LPRNet 样本进度 {idx}/{len(records)}", flush=True)
    return images, labels


def _accuracy(net, images, labels, limit=400):
    net.eval()
    exact = char_hit = char_all = 0
    n = min(limit, len(images))
    with torch.no_grad():
        for i in range(n):
            logits = net(images[i].unsqueeze(0))[0]
            pred, _ = greedy_decode(logits, CHARS, BLANK)
            gt = "".join(CHARS[k] for k in labels[i])
            exact += int(pred == gt)
            char_all += len(gt)
            char_hit += sum(a == b for a, b in zip(pred, gt))
    net.train()
    return exact / max(1, n), char_hit / max(1, char_all)


def train_lprnet(train_records, val_records, save_path, epochs=12, batch_size=64, lr=1e-3):
    rng = random.Random(2026)
    print("准备 LPRNet 训练样本（四点矫正、检测框矫正、原框裁剪）...")
    t0 = time.perf_counter()
    train_x, train_y = _collect(train_records, rng, jitter=True)
    val_x, val_y = _collect(val_records, rng, jitter=False)
    print(f"LPRNet 样本 train={len(train_x)} val={len(val_x)}")
    class_num = BLANK + 1
    net = LPRNet(class_num=class_num, dropout_rate=0.5)
    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    optim = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    best_acc, best_char, best_state, wait = -1.0, -1.0, None, 0
    net.train()
    for epoch in range(1, epochs + 1):
        order = list(range(len(train_x)))
        rng.shuffle(order)
        total, steps = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            xs = torch.stack([train_x[i] for i in batch])
            ys = [train_y[i] for i in batch]
            targets = torch.tensor([i for seq in ys for i in seq], dtype=torch.long)
            target_len = torch.tensor([len(seq) for seq in ys], dtype=torch.long)
            logits = net(xs)
            log_probs = logits.log_softmax(1).permute(2, 0, 1)
            input_len = torch.full((xs.size(0),), log_probs.size(0), dtype=torch.long)
            loss = criterion(log_probs, targets, input_len, target_len)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optim.step()
            total += float(loss.item())
            steps += 1
        acc, char_acc = _accuracy(net, val_x, val_y)
        sample = ""
        if val_x:
            net.eval()
            with torch.no_grad():
                sample, _ = greedy_decode(net(val_x[0].unsqueeze(0))[0], CHARS, BLANK)
            net.train()
        print(
            f"LPRNet epoch {epoch}/{epochs} loss={total / max(1, steps):.3f} "
            f"val_acc={acc:.3f} char={char_acc:.3f} sample={sample}"
        )
        improved = (char_acc > best_char + 1e-4) or (abs(char_acc - best_char) <= 1e-4 and acc > best_acc)
        if improved:
            best_acc, best_char = acc, char_acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 4 and epoch >= 8:
                print("LPRNet 早停")
                break
        if epoch in (6, 10):
            for group in optim.param_groups:
                group["lr"] *= 0.3
    if best_state is not None:
        net.load_state_dict(best_state)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": net.state_dict(),
            "chars": CHARS,
            "blank": BLANK,
            "class_num": class_num,
            "dropout": 0.0,
        },
        save_path,
    )
    elapsed = time.perf_counter() - t0
    print(f"LPRNet 完成，用时 {elapsed:.1f}s，验证整牌准确率 {best_acc:.3f}，字符准确率 {best_char:.3f}")
    return {
        "train_seconds": elapsed,
        "val_exact_accuracy": best_acc,
        "val_char_accuracy": best_char,
        "train_samples": len(train_x),
    }
