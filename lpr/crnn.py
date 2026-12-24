import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

from lpr.ccpd import CHARS, DIGITS, LETTERS, PROVINCES
from lpr.io_utils import imread
from lpr.paths import FONT_PATH
from lpr.vision import rectify_plate, warp_plate

IMG_W, IMG_H = 160, 32


class CRNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
        )
        self.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256, n_classes)

    def forward(self, x):
        feat = self.cnn(x)
        b, c, h, w = feat.shape
        feat = feat.permute(0, 3, 1, 2).contiguous().view(b, w, c * h)
        seq, _ = self.rnn(feat)
        return self.fc(seq)


def to_tensor(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    gray = cv2.resize(gray, (IMG_W, IMG_H))
    arr = gray.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0)


def _jitter(bgr, rng):
    out = bgr.astype(np.float32)
    out = out * rng.uniform(0.65, 1.35) + rng.uniform(-25, 25)
    if rng.random() < 0.45:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (k, k), 0).astype(np.float32)
    if rng.random() < 0.5:
        out += np.random.normal(0, rng.uniform(3, 12), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _render_plate(text, rng):
    green = len(text) >= 8 or rng.random() < 0.12
    width, height = 220, 70
    bg = (40, 150, 70) if green else (20, 62, 168)
    fg = (20, 20, 20) if green else (245, 245, 245)
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    draw.rectangle([1, 1, width - 2, height - 2], outline=(230, 230, 230), width=2)
    font = ImageFont.truetype(str(FONT_PATH), 40)
    slot = (width - 16) / len(text)
    for i, ch in enumerate(text):
        x = 8 + i * slot + rng.uniform(-1.5, 1.5)
        y = rng.uniform(8, 16)
        draw.text((x, y), ch, fill=fg, font=font)
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return _jitter(bgr, rng)


def _random_text(rng):
    chars = [rng.choice(PROVINCES), rng.choice(LETTERS)]
    n_rest = 6 if rng.random() < 0.08 else 5
    pool = LETTERS + DIGITS
    chars.extend(rng.choice(pool) for _ in range(n_rest))
    return "".join(chars)


def _encode(text):
    ids = []
    for ch in text:
        if ch not in CHARS:
            return None
        ids.append(CHARS.index(ch) + 1)
    return ids


def greedy_decode(logits, chars):
    prob = torch.softmax(logits, dim=-1)
    index = prob.argmax(dim=-1).tolist()
    confs = prob.max(dim=-1).values.tolist()
    out, used, prev = [], [], 0
    for idx, conf in zip(index, confs):
        if idx != 0 and idx != prev:
            out.append(chars[idx - 1])
            used.append(conf)
        prev = idx
    text = "".join(out)
    conf = float(sum(used) / len(used)) if used else 0.0
    return text, conf


class PlateOCR:
    def __init__(self, path):
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        self.chars = ckpt["chars"]
        self.net = CRNN(ckpt["nclass"])
        self.net.load_state_dict(ckpt["state"])
        self.net.eval()

    @torch.no_grad()
    def read(self, plate_bgr):
        if plate_bgr is None or plate_bgr.size == 0:
            return "", 0.0
        tensor = to_tensor(plate_bgr).unsqueeze(0)
        logits = self.net(tensor)[0]
        return greedy_decode(logits, self.chars)

    def read_from_scene(self, image, box):
        views = []
        rectified = rectify_plate(image, box, size=(220, 70))
        if rectified is not None:
            views.append(rectified)
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            views.append(cv2.resize(image[y1:y2, x1:x2], (220, 70)))
        best = ("", 0.0)
        for view in views:
            text, conf = self.read(view)
            if conf > best[1]:
                best = (text, conf)
        return best


def _collect_samples(records, rng, synthetic=2000, jitter=True):
    images, labels = [], []
    for rec in records:
        image = imread(rec["image"])
        if image is None:
            continue
        text = rec["text"]
        encoded = _encode(text)
        if not encoded:
            continue
        try:
            warped = warp_plate(image, rec["vertices"], size=(220, 70))
            images.append(to_tensor(_jitter(warped, rng) if jitter else warped))
            labels.append(encoded)
        except Exception:
            pass
        x1, y1, x2, y2 = [int(v) for v in rec["bbox"]]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 > 8 and y2 - y1 > 8:
            crop = cv2.resize(image[y1:y2, x1:x2], (220, 70))
            images.append(to_tensor(_jitter(crop, rng) if jitter else crop))
            labels.append(encoded)
    for _ in range(synthetic):
        text = _random_text(rng)
        encoded = _encode(text)
        images.append(to_tensor(_render_plate(text, rng)))
        labels.append(encoded)
    return images, labels


def _accuracy(net, images, labels, chars, limit=240):
    net.eval()
    exact, char_hit, char_all = 0, 0, 0
    n = min(limit, len(images))
    with torch.no_grad():
        for i in range(n):
            logits = net(images[i].unsqueeze(0))[0]
            pred, _ = greedy_decode(logits, chars)
            gt = "".join(chars[k - 1] for k in labels[i])
            exact += int(pred == gt)
            char_all += len(gt)
            char_hit += sum(a == b for a, b in zip(pred, gt))
    net.train()
    return exact / max(1, n), char_hit / max(1, char_all)


def train_crnn(train_records, val_records, save_path, epochs=8, batch_size=64):
    rng = random.Random(2026)
    print("准备 CRNN 训练样本（真实矫正车牌 + 合成车牌）...")
    t0 = time.perf_counter()
    train_x, train_y = _collect_samples(train_records, rng, synthetic=2000)
    val_x, val_y = _collect_samples(val_records, rng, synthetic=0, jitter=False)
    print(f"CRNN 样本 train={len(train_x)} val={len(val_x)}")
    n_classes = len(CHARS) + 1
    net = CRNN(n_classes)
    # 空白类偏置略压低，减轻 CTC 训练初期全部输出空白
    with torch.no_grad():
        net.fc.bias[0] = -1.5
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)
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
            log_probs = logits.log_softmax(2).permute(1, 0, 2)
            input_len = torch.full((xs.size(0),), log_probs.size(0), dtype=torch.long)
            loss = criterion(log_probs, targets, input_len, target_len)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optim.step()
            total += float(loss.item())
            steps += 1
        acc, char_acc = _accuracy(net, val_x, val_y, CHARS)
        sample = ""
        if val_x:
            net.eval()
            with torch.no_grad():
                sample, _ = greedy_decode(net(val_x[0].unsqueeze(0))[0], CHARS)
            net.train()
        print(f"CRNN epoch {epoch}/{epochs} loss={total / max(1, steps):.3f} val_acc={acc:.3f} char={char_acc:.3f} sample={sample}")
        improved = (char_acc > best_char + 1e-4) or (abs(char_acc - best_char) <= 1e-4 and acc > best_acc)
        if improved:
            best_acc = acc
            best_char = char_acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 6 and epoch >= 16:
                print("CRNN 早停")
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "chars": CHARS, "nclass": n_classes}, save_path)
    elapsed = time.perf_counter() - t0
    char_acc = _accuracy(net, val_x, val_y, CHARS)[1] if val_x else 0.0
    print(f"CRNN 完成，用时 {elapsed:.1f}s，验证整牌准确率 {best_acc:.3f}，字符准确率 {best_char:.3f}")
    return {"train_seconds": elapsed, "val_exact_accuracy": best_acc, "val_char_accuracy": best_char, "train_samples": len(train_x)}
