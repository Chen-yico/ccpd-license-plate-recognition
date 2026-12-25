import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lpr.paths import FONT_PATH


def needs_enhancement(plate):
    """在统一裁剪尺寸上检查曝光和清晰度。"""
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    return np.percentile(gray, 85) < 115 or cv2.Laplacian(gray, cv2.CV_32F).var() < 100


def plate_variants(plate):
    """用几种灰度与切分偏移生成候选，避免单次锐化决定字符。"""
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(gray, [5, 95])
    # 只拉伸主体灰度区间，避免反光点主导亮度或将暗区噪声无限放大。
    contrast = np.clip(35 + (gray.astype(float) - lo) * (180 / max(30, hi - lo)), 0, 255).astype(np.uint8)
    smooth = cv2.GaussianBlur(contrast, (0, 0), 1.4)
    sharp = cv2.addWeighted(contrast, 1.75, smooth, -0.75, 0)
    yield gray
    # 对质量较差的视图多计一次锐化结果，清晰的视图多计一次原图。
    yield sharp if needs_enhancement(plate) else gray
    yield contrast
    yield sharp
    for view in (gray, sharp):
        for dx in (-3, 3):
            shift = np.float32([[1, 0, dx], [0, 1, 0]])
            yield cv2.warpAffine(view, shift, gray.shape[::-1], borderMode=cv2.BORDER_REPLICATE)


def order_points(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def warp_plate(image, pts, size=(220, 70)):
    src = order_points(pts)
    width, height = size
    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (width, height))


def _clip_box(box, width, height, margin=0.08):
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw, bh = x2 - x1, y2 - y1
    x1 -= bw * margin
    x2 += bw * margin
    y1 -= bh * margin
    y2 += bh * margin
    x1 = int(max(0, min(width - 1, x1)))
    y1 = int(max(0, min(height - 1, y1)))
    x2 = int(max(0, min(width, x2)))
    y2 = int(max(0, min(height, y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _plate_quad(crop):
    if crop is None or crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    masks = [
        cv2.inRange(hsv, (90, 50, 40), (135, 255, 255)),
        cv2.inRange(hsv, (8, 50, 50), (40, 255, 255)),
        cv2.inRange(hsv, (35, 35, 35), (95, 255, 255)),
    ]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    best = None
    best_area = 0
    area_crop = crop.shape[0] * crop.shape[1]
    for mask in masks:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < area_crop * 0.15 or area <= best_area:
                continue
            rect = cv2.minAreaRect(contour)
            w, h = rect[1]
            if min(w, h) < 8:
                continue
            aspect = max(w, h) / (min(w, h) + 1e-6)
            if aspect < 1.6 or aspect > 7.5:
                continue
            best = cv2.boxPoints(rect)
            best_area = area
    return best


def tighten_plate(plate, size=(220, 70)):
    """按车牌底色收紧画面，使推理裁剪与训练时的四点矫正图一致。"""
    if plate is None or plate.size == 0:
        return plate
    hsv = cv2.cvtColor(plate, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (90, 50, 40), (135, 255, 255))
    mask |= cv2.inRange(hsv, (8, 50, 50), (40, 255, 255))
    mask |= cv2.inRange(hsv, (35, 35, 35), (95, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    ys, xs = np.where(mask > 0)
    if xs.size < 80:
        return cv2.resize(plate, size)
    crop = plate[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    if crop.size == 0:
        return cv2.resize(plate, size)
    return cv2.resize(crop, size)


def plate_corners(image, box):
    """在检测框内用车牌底色轮廓的四个对角极值点估计角点。"""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    mx = int(max(2, (x2 - x1) * 0.05))
    my = int(max(2, (y2 - y1) * 0.08))
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(width - 1, x2 + mx), min(height - 1, y2 + my)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = image[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 60, 40), (135, 255, 255))
    mask |= cv2.inRange(hsv, (10, 60, 60), (38, 255, 255))
    mask |= cv2.inRange(hsv, (40, 40, 40), (90, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 80:
        return None
    pts = contour.reshape(-1, 2).astype(np.float32)
    summed = pts[:, 0] + pts[:, 1]
    diff = np.diff(pts, axis=1).reshape(-1)
    quad = np.array(
        [pts[np.argmin(summed)], pts[np.argmin(diff)], pts[np.argmax(summed)], pts[np.argmax(diff)]],
        dtype=np.float32,
    )
    quad = order_points(quad)
    quad[:, 0] += x1
    quad[:, 1] += y1
    return quad


def rectify_plate(image, box, size=(220, 70)):
    quad = plate_corners(image, box)
    if quad is not None:
        return warp_plate(image, quad, size=size)
    height, width = image.shape[:2]
    clipped = _clip_box(box, width, height, margin=0.04)
    if clipped is None:
        return None
    x1, y1, x2, y2 = clipped
    return cv2.resize(image[y1:y2, x1:x2], size)


def annotate(image, plates):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(FONT_PATH), 22)
    for plate in plates:
        x1, y1, x2, y2 = [int(v) for v in plate["bbox"]]
        draw.rectangle([x1, y1, x2, y2], outline=(61, 225, 255), width=3)
        label = f"{plate.get('text') or '未识别'}  {plate.get('conf', 0) * 100:.0f}%"
        top = max(0, y1 - 28)
        draw.rectangle([x1, top, x1 + 18 * max(4, len(label)), y1], fill=(4, 24, 42))
        draw.text((x1 + 4, top + 2), label, fill=(186, 246, 255), font=font)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
