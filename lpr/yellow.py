"""Optional yellow-background detector and seven-character recognizer."""
import cv2
import numpy as np
import torch

from lpr.ccpd import CHARS, LETTERS, PROVINCES
from lpr.metrics import iou_box
from lpr.plate_cnn import PlateCNN, combine_logits
from lpr.province import load_province, refine
from lpr.vision import order_points, warp_plate
from lpr.yolo_detector import YoloDetector


def mask(image):
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (11, 90, 65), (37, 255, 255))


def yellow_box(image, box):
    h, w = image.shape[:2]
    x, y, X, Y = np.rint(box[:4]).astype(int)
    roi = image[max(0,y):min(h,Y), max(0,x):min(w,X)]
    return bool(roi.size and cv2.countNonZero(mask(roi)) > .28 * roi.shape[0] * roi.shape[1])


def color_warp(image, box):
    x, y, X, Y = box[:4]
    w, h = X-x, Y-y
    left, top = max(0,int(x-.12*w)), max(0,int(y-.2*h))
    roi = image[top:int(Y+.2*h)+1, left:int(X+.12*w)+1]
    if not roi.size:
        return None
    binary = cv2.morphologyEx(mask(roi), cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    if not .36*w*h < cv2.contourArea(hull) < 1.28*w*h:
        return None
    for fraction in (.015, .025, .04, .055):
        pts = cv2.approxPolyDP(hull, cv2.arcLength(hull, True)*fraction, True)
        if len(pts) == 4:
            quad = order_points(pts)
            if abs(cv2.contourArea(quad)) > .34*w*h:
                return warp_plate(roi, quad, size=(160,48))
    return None


class YellowBranch:
    def __init__(self, folder, device):
        self.detector = YoloDetector(folder/"yellow_det.pt", conf=.35, imgsz=416, device=device)
        self.net = PlateCNN()
        self.net.load_state_dict(torch.load(folder/"yellow_ocr.pt", map_location="cpu", weights_only=True))
        self.net.to(device).eval()
        self.device = device
        self.balanced = None
        self.province = load_province(folder,device)

    def detect(self, image, boxes, original):
        # Only retry a missed plate or refine a yellow detection.
        if boxes and not any(yellow_box(image,b) for b in boxes):
            return boxes
        candidates = [b for b in self.detector.detect(image) if yellow_box(image,b)]
        if not candidates and not boxes:
            weak = original.detect(image, conf=.04)
            for contour in cv2.findContours(mask(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x,y,w,h = cv2.boundingRect(contour)
                if w<45 or not 1.8*h<w<5.6*h or cv2.contourArea(contour)<.32*w*h:
                    continue
                bbox = (x,y,x+w,y+h)
                match = next((b for b in weak if iou_box(bbox,b)>.55),None)
                if match and yellow_box(image,bbox) and color_warp(image,bbox) is not None:
                    candidates.append((*bbox,match[4]))
        return candidates + [b for b in boxes if not any(iou_box(b,c)>.4 for c in candidates)]

    @torch.inference_mode()
    def read(self, image, box, enhance=True):
        x,y,X,Y = np.rint(box[:4]).astype(int)
        rect = cv2.resize(image[max(y,0):Y+1,max(x,0):X+1], (160,48))
        warped = color_warp(image,box)
        views = [rect] if warped is None else [warped,rect]
        gray = [255-cv2.cvtColor(v,cv2.COLOR_BGR2GRAY) for v in views]
        if enhance:
            gray += [cv2.addWeighted(g,1.7,cv2.GaussianBlur(g,(0,0),1.2),-.7,0) for g in gray]
        batch = torch.from_numpy(np.stack(gray)).to(self.device).float()[:,None]/255
        logits = self.net(batch)[:,:7,:len(CHARS)]
        if self.balanced is not None:
            # Yellow OCR uses inverted crops. CLPR saw the original polarity.
            logits = combine_logits(logits,self.balanced(1-batch)[:,:7,:len(CHARS)])
        if enhance:
            logits = (logits[:len(views)]*2 + logits[len(views):])/3
        n = len(PROVINCES)
        logits[:,0,n:] = -torch.inf
        logits[:,1:,:n] = -torch.inf
        logits[:,1,n+len(LETTERS):] = -torch.inf
        probs = logits.softmax(-1)
        weights = probs.amax(-1).mean(1).mul(12).softmax(0)
        averaged = (probs*weights[:,None,None]).sum(0)
        score, ids = refine(self.province,batch,averaged).max(-1)
        return "".join(CHARS[i] for i in ids.tolist()), float(score.mean())
