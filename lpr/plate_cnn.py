"""Shared character classifier with context from the whole rectified plate."""
import cv2
import numpy as np
import torch
from torch import nn

from lpr.ccpd import CHARS, LETTERS, PROVINCES
from lpr.corners import CornerPredictor
from lpr.province import load_province, refine
from lpr.vision import needs_enhancement, rectify_plate

BLANK = len(CHARS)


class PlateCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        prev = 1
        for width, stride in [(32, 2), (48, 1), (64, 2), (64, 1), (96, 2),
                              (128, 1), (160, (2, 1)), (192, 1)]:
            layers.extend([nn.Conv2d(prev, width, 3, stride, 1, bias=False),
                           nn.BatchNorm2d(width), nn.SiLU(inplace=True)])
            prev = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(192, 256, (3, 3), bias=False), nn.BatchNorm2d(256), nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 8)), nn.Dropout(.15),
            nn.Conv2d(256, BLANK+1, 1))

    def forward(self, x):
        # Normalize per plate so dark and bright plates have comparable contrast.
        var, mean = torch.var_mean(x, dim=(2, 3), keepdim=True, correction=0)
        x = (x - mean) * torch.rsqrt(var + .001)
        return self.head(self.features(x)).squeeze(2).transpose(1, 2)


def load_balanced(path, device):
    if not path.is_file():
        return None
    net = PlateCNN()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


def combine_logits(old, new):
    """Give the more confident view a larger vote, keeping both models involved."""
    old_score = old.softmax(-1).amax(-1).mean(1,keepdim=True)
    new_score = new.softmax(-1).amax(-1).mean(1,keepdim=True)
    weight = (.48 + 1.8*(new_score-old_score)).clamp(.18,.86)
    return torch.lerp(old,new,weight.unsqueeze(-1))


class ContextOCR:
    def __init__(self, folder, device="cpu"):
        self.net = PlateCNN()
        self.net.load_state_dict(torch.load(folder/"plate_cnn.pt", weights_only=True, map_location="cpu"))
        self.net.to(device).eval()
        self.device = device
        self.balanced = load_balanced(folder/"clpr.pt",device)
        self.province = load_province(folder,device)
        self.corners = CornerPredictor(folder/"corners.pt")
        self.corners.net.to(device)

    @torch.inference_mode()
    def read_from_scene(self, image, box, enhance=True):
        plate = self.corners.warp(image, box, size=(160, 48))
        if plate is None:
            plate = rectify_plate(image, box, size=(160, 48))
        if plate is None:
            return "", 0.
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        views = [gray]
        if enhance and needs_enhancement(plate):
            views.append(cv2.addWeighted(gray, 1.8, cv2.GaussianBlur(gray, (0, 0), 1.2), -.8, 0))
            views.append(cv2.createCLAHE(clipLimit=2., tileGridSize=(4, 2)).apply(gray))
        batch = torch.from_numpy(np.stack(views)).to(self.device).float()[:, None] / 255
        logits = self.net(batch)
        if self.balanced is not None:
            logits = combine_logits(logits,self.balanced(batch))
        logits = logits.mean(0)
        n = len(PROVINCES)
        logits[0, n:] = -torch.inf
        logits[1:, :n] = -torch.inf
        logits[1, n+len(LETTERS):] = -torch.inf
        logits[:7, BLANK] = -torch.inf
        conf, ids = refine(self.province,batch,logits.softmax(1)).max(1)
        text = "".join(CHARS[i] for i in ids.tolist() if i != BLANK)
        return text, float(conf[:len(text)].mean())
