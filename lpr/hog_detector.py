import time

import cv2
import joblib
import numpy as np
from sklearn.svm import LinearSVC

from lpr.io_utils import imread
from lpr.metrics import iou_box, prf
from lpr.vision import warp_plate

WIN = (128, 64)


def _descriptor():
    return cv2.HOGDescriptor(WIN, (16, 16), (8, 8), (8, 8), 9)


def hog_feature(bgr, hog=None):
    if bgr is None or bgr.size == 0:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    gray = cv2.resize(gray, WIN)
    feat = (hog or _descriptor()).compute(gray)
    if feat is None:
        return None
    return feat.reshape(-1)


def proposals(image, limit=24):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = [
        cv2.inRange(hsv, (90, 60, 40), (130, 255, 255)),
        cv2.inRange(hsv, (8, 60, 60), (40, 255, 255)),
        cv2.inRange(hsv, (35, 40, 40), (95, 255, 255)),
    ]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    boxes = []
    for mask in masks:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes.extend(_keep_contour(c) for c in contours)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edge = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    contours, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ranked = []
    for contour in contours:
        box = _keep_contour(contour)
        if box is not None:
            ranked.append(((box[2] - box[0]) * (box[3] - box[1]), box))
    ranked.sort(key=lambda item: item[0], reverse=True)
    boxes.extend(box for _, box in ranked[:16])
    kept = []
    for box in boxes:
        if box is None:
            continue
        if all(iou_box(box, old) < 0.5 for old in kept):
            kept.append(box)
        if len(kept) >= limit:
            break
    return kept


def _keep_contour(contour):
    x, y, w, h = cv2.boundingRect(contour)
    if h < 12 or w < 28:
        return None
    aspect = w / float(h)
    if aspect < 1.7 or aspect > 6.8 or w * h < 400:
        return None
    return (x, y, x + w, y + h)


def _nms(boxes, scores, thr=0.4, top=3):
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order) and len(keep) < top:
        i = int(order[0])
        keep.append(i)
        rest = []
        for j in order[1:]:
            if iou_box(boxes[i], boxes[j]) < thr:
                rest.append(j)
        order = np.array(rest, dtype=int)
    return keep


class HogSvmDetector:
    def __init__(self, path):
        blob = joblib.load(path)
        self.clf = blob["clf"]
        self.threshold = float(blob["threshold"])
        self.hog = _descriptor()

    def detect(self, image, threshold=None):
        thr = self.threshold if threshold is None else threshold
        boxes, scores = [], []
        for box in proposals(image):
            x1, y1, x2, y2 = box
            feat = hog_feature(image[y1:y2, x1:x2], self.hog)
            if feat is None:
                continue
            score = float(self.clf.decision_function([feat])[0])
            if score >= thr:
                boxes.append(box)
                scores.append(score)
        if not boxes:
            return []
        chosen = _nms(boxes, np.array(scores))
        out = []
        for i in chosen:
            x1, y1, x2, y2 = boxes[i]
            out.append((float(x1), float(y1), float(x2), float(y2), float(scores[i])))
        return out


def _random_negative(image, gt, rng):
    h, w = image.shape[:2]
    for _ in range(12):
        bw = int(rng.integers(70, min(320, w - 1)))
        bh = int(bw / rng.uniform(2.0, 4.5))
        if bh < 18 or bh >= h or bw >= w:
            continue
        x = int(rng.integers(0, w - bw))
        y = int(rng.integers(0, h - bh))
        box = (x, y, x + bw, y + bh)
        if iou_box(box, gt) < 0.1:
            return image[y : y + bh, x : x + bw]
    return None


def train_hog(train_records, val_records, save_path, rng=None):
    rng = rng or np.random.default_rng(2026)
    hog = _descriptor()
    feats, labels = [], []
    t0 = time.perf_counter()
    print("提取 HOG 特征...")
    for rec in train_records:
        image = imread(rec["image"])
        if image is None:
            continue
        try:
            plate = warp_plate(image, rec["vertices"], size=WIN)
        except Exception:
            x1, y1, x2, y2 = [int(v) for v in rec["bbox"]]
            plate = image[max(0, y1) : y2, max(0, x1) : x2]
        feat = hog_feature(plate, hog)
        if feat is not None:
            feats.append(feat)
            labels.append(1)
            noisy = np.clip(plate.astype(np.float32) + rng.normal(0, 8, plate.shape), 0, 255).astype(np.uint8)
            feat2 = hog_feature(noisy, hog)
            if feat2 is not None:
                feats.append(feat2)
                labels.append(1)
        for _ in range(3):
            neg = _random_negative(image, rec["bbox"], rng)
            if neg is None:
                continue
            feat = hog_feature(neg, hog)
            if feat is not None:
                feats.append(feat)
                labels.append(0)
    x = np.vstack(feats)
    y = np.array(labels)
    print(f"HOG 样本 {len(y)}，正样本 {int(y.sum())}，开始训练 SVM")
    clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=8000, dual=False)
    clf.fit(x, y)

    cached = []
    for rec in val_records:
        image = imread(rec["image"])
        if image is None:
            continue
        boxes, scores = [], []
        for box in proposals(image):
            x1, y1, x2, y2 = [int(v) for v in box]
            feat = hog_feature(image[y1:y2, x1:x2], hog)
            if feat is None:
                continue
            boxes.append(box)
            scores.append(float(clf.decision_function([feat])[0]))
        cached.append((rec["bbox"], boxes, scores))

    best_thr, best_f1 = 0.0, -1.0
    for thr in np.linspace(-1.2, 1.6, 29):
        tp = fp = fn = 0
        for gt, boxes, scores in cached:
            preds = [b for b, s in zip(boxes, scores) if s >= thr]
            hit = False
            for box in preds:
                if (not hit) and iou_box(gt, box) >= 0.5:
                    tp += 1
                    hit = True
                else:
                    fp += 1
            if not hit:
                fn += 1
        _, _, f1 = prf(tp, fp, fn)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "threshold": best_thr}, save_path)
    elapsed = time.perf_counter() - t0
    print(f"HOG-SVM 完成，用时 {elapsed:.1f}s，验证检测 F1={best_f1:.3f}，阈值 {best_thr:.2f}")
    return {"train_seconds": elapsed, "threshold": best_thr, "val_detect_f1": best_f1, "samples": int(len(y))}
