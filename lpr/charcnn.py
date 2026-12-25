import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from lpr.ccpd import CHARS, DIGITS, LETTERS, PROVINCES
from lpr.crnn import _random_text, _render_plate
from lpr.io_utils import imread
from lpr.vision import needs_enhancement, plate_variants, rectify_plate, tighten_plate, warp_plate


def _maybe_corners(model_dir):
    try:
        from lpr.corners import CornerPredictor
        path = model_dir / "corners.pt"
        if path.exists():
            return CornerPredictor(path)
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        raise RuntimeError("无法加载角点模型，请检查 corners.pt") from exc
    return None

PROVINCE_IDS = list(range(len(PROVINCES)))
LETTER_IDS = list(range(len(PROVINCES), len(PROVINCES) + len(LETTERS)))
TAIL_IDS = list(range(len(PROVINCES), len(CHARS)))


class CharCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def char_tensor(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.resize(gray, (32, 32))
    arr = gray.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0)


def split_slots(plate, count):
    h, w = plate.shape[:2]
    x0, x1 = int(w * 0.035), int(w * 0.985)
    y0, y1 = int(h * 0.10), int(h * 0.92)
    span = max(1, x1 - x0)
    crops = []
    for i in range(count):
        a = x0 + int(i * span / count)
        b = x0 + int((i + 1) * span / count)
        crops.append(plate[y0:y1, max(0, a) : min(w, b)])
    return crops


def _augment_crop(crop, rng):
    out = crop.astype(np.float32)
    out = out * rng.uniform(0.7, 1.3) + rng.uniform(-18, 18)
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (3, 3), 0).astype(np.float32)
    # 少量模拟低照度与水平运动拖影，保留大部分正常样本。
    if rng.random() < 0.12:
        out = 255 * np.power(np.clip(out / 255, 0, 1), rng.uniform(1.4, 2.2))
    if rng.random() < 0.10:
        out = cv2.blur(out, (rng.choice((3, 5)), 1))
    return np.clip(out, 0, 255).astype(np.uint8)


def _collect(records, rng, synthetic=1500, augment=True):
    xs, ys = [], []
    for rec in records:
        image = imread(rec["image"])
        if image is None:
            continue
        text = rec["text"]
        # 用与推理相同的检测框矫正，避免只在四点精裁图上训练
        plates = []
        rectified = rectify_plate(image, rec["bbox"], size=(220, 70))
        if rectified is not None:
            plates.append(rectified)
        x1, y1, x2, y2 = [int(v) for v in rec["bbox"]]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 > 8 and y2 - y1 > 8:
            plates.append(cv2.resize(image[y1:y2, x1:x2], (220, 70)))
        try:
            from lpr.vision import warp_plate
            plates.append(warp_plate(image, rec["vertices"], size=(220, 70)))
        except Exception:
            pass
        for plate in plates:
            for crop, ch in zip(split_slots(plate, len(text)), text):
                if ch not in CHARS or crop.size == 0:
                    continue
                xs.append(char_tensor(_augment_crop(crop, rng) if augment else crop))
                ys.append(CHARS.index(ch))
    for _ in range(synthetic):
        text = _random_text(rng)
        plate = _render_plate(text, rng)
        for crop, ch in zip(split_slots(plate, len(text)), text):
            if crop.size == 0:
                continue
            xs.append(char_tensor(crop))
            ys.append(CHARS.index(ch))
    return xs, ys


class PlateOCR:
    def __init__(self, path):
        from pathlib import Path
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        self.chars = ckpt["chars"]
        self.net = CharCNN(len(self.chars))
        self.net.load_state_dict(ckpt["state"])
        self.net.eval()
        self.corners = _maybe_corners(Path(path).parent)

    def _probabilities(self, crops):
        batch = torch.stack([char_tensor(c) for c in crops])
        with torch.no_grad():
            return torch.softmax(self.net(batch), dim=1)

    def _decode(self, prob):
        allowed = [PROVINCE_IDS, LETTER_IDS] + [TAIL_IDS] * (len(prob) - 2)
        chars, confs = [], []
        for i, row in enumerate(prob):
            mask = torch.full_like(row, -1.0)
            idx = allowed[i] if i < len(allowed) else TAIL_IDS
            mask[idx] = row[idx]
            best = int(mask.argmax())
            chars.append(self.chars[best])
            confs.append(float(row[best]))
        return "".join(chars), float(sum(confs) / len(confs))

    def _read_crop(self, plate_bgr):
        hsv = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2HSV)
        green = float(((hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 95) & (hsv[:, :, 1] > 40)).mean())
        count = 8 if green > 0.28 else 7
        return self._decode(self._probabilities(split_slots(plate_bgr, count)))

    def read(self, plate_bgr):
        if plate_bgr is None or plate_bgr.size == 0:
            return "", 0.0
        return self._read_crop(tighten_plate(plate_bgr))

    def _read_views(self, views, enhance):
        if not views:
            return "", 0.0
        candidates = [(self._read_crop(view), view) for view in views]
        (text, conf), best = max(candidates, key=lambda item: item[0][1])
        if not enhance or conf >= 0.97 or not needs_enhancement(best):
            return text, conf
        # 只融合同长度车牌，原图置信度越高，其各字符投票权重越大。
        count = len(text)
        votes = []
        weights = []
        for (label, score), view in candidates:
            if len(label) != count:
                continue
            crops = [crop for variant in plate_variants(view) for crop in split_slots(variant, count)]
            probs = self._probabilities(crops).view(-1, count, len(self.chars))
            votes.append(probs.mean(0))
            weights.append(score ** 4)
        weights = torch.tensor(weights).view(-1, 1, 1)
        return self._decode((torch.stack(votes) * weights).sum(0) / weights.sum().clamp_min(1e-12))

    def read_from_scene(self, image, box, enhance=True):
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
        return self._read_views([tighten_plate(view) for view in views], enhance)


def train_charcnn(train_records, val_records, save_path, epochs=10, batch_size=128):
    rng = random.Random(2026)
    print("准备字符分类样本...")
    t0 = time.perf_counter()
    train_x, train_y = _collect(train_records, rng, synthetic=1200)
    val_x, val_y = _collect(val_records, rng, synthetic=0, augment=False)
    print(f"字符样本 train={len(train_x)} val={len(val_x)}")
    net = CharCNN(len(CHARS))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        net.train()
        order = list(range(len(train_x)))
        rng.shuffle(order)
        total, steps = 0.0, 0
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            xb = torch.stack([train_x[i] for i in ids])
            yb = torch.tensor([train_y[i] for i in ids], dtype=torch.long)
            loss = loss_fn(net(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
        net.eval()
        correct = 0
        with torch.no_grad():
            for start in range(0, len(val_x), 256):
                xb = torch.stack(val_x[start : start + 256])
                pred = net(xb).argmax(1).tolist()
                correct += sum(int(p == y) for p, y in zip(pred, val_y[start : start + 256]))
        acc = correct / max(1, len(val_x))
        print(f"CharCNN epoch {epoch}/{epochs} loss={total / max(1, steps):.3f} val_char={acc:.3f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_state:
        net.load_state_dict(best_state)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "chars": CHARS}, save_path)
    elapsed = time.perf_counter() - t0
    print(f"CharCNN 完成，用时 {elapsed:.1f}s，验证字符准确率 {best_acc:.3f}")
    return {"train_seconds": elapsed, "val_char_accuracy": best_acc, "val_exact_accuracy": None, "train_samples": len(train_x)}
