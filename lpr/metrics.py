def iou_box(a, b):
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def char_recall(pred, gt):
    if not gt:
        return 0.0
    import difflib

    matcher = difflib.SequenceMatcher(None, pred or "", gt)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(gt)


class ScoreBag:
    """累计检测与端到端识别计数。每张图默认一块车牌。"""

    def __init__(self):
        self.images = 0
        self.det_tp = 0
        self.det_fp = 0
        self.det_fn = 0
        self.det_hit = 0
        self.e2e_tp = 0
        self.e2e_fp = 0
        self.e2e_fn = 0
        self.e2e_hit = 0
        self.char_sum = 0.0
        self.infer_ms = 0.0
        self.det_ms = 0.0
        self.rec_ms = 0.0

    def add(self, gt_box, gt_text, preds, infer_ms, det_ms, rec_ms, iou_thr=0.5):
        """preds: list of dict bbox, text。"""
        self.images += 1
        self.infer_ms += infer_ms
        self.det_ms += det_ms
        self.rec_ms += rec_ms

        used = False
        det_ok = False
        text_ok = False
        best_text = ""
        best_iou = 0.0
        for pred in preds:
            score = iou_box(gt_box, pred["bbox"])
            if (not used) and score >= iou_thr:
                used = True
                det_ok = True
                self.det_tp += 1
                best_iou = score
                best_text = pred.get("text") or ""
                if best_text == gt_text:
                    text_ok = True
                    self.e2e_tp += 1
                else:
                    self.e2e_fp += 1
            else:
                self.det_fp += 1
                self.e2e_fp += 1
        if not det_ok:
            self.det_fn += 1
        if not text_ok:
            self.e2e_fn += 1
        if det_ok:
            self.det_hit += 1
        if text_ok:
            self.e2e_hit += 1
        judged = best_text if best_iou >= iou_thr else (preds[0]["text"] if preds else "")
        self.char_sum += char_recall(judged, gt_text)

    def summary(self):
        dp, dr, df = prf(self.det_tp, self.det_fp, self.det_fn)
        ep, er, ef = prf(self.e2e_tp, self.e2e_fp, self.e2e_fn)
        n = max(1, self.images)
        return {
            "images": self.images,
            "detection": {
                "accuracy": self.det_hit / n if self.images else 0.0,
                "precision": dp,
                "recall": dr,
                "f1": df,
            },
            "end2end": {
                "accuracy": self.e2e_hit / n if self.images else 0.0,
                "precision": ep,
                "recall": er,
                "f1": ef,
            },
            "char_accuracy": self.char_sum / n if self.images else 0.0,
            "infer_ms": self.infer_ms / n if self.images else 0.0,
            "detect_ms": self.det_ms / n if self.images else 0.0,
            "recog_ms": self.rec_ms / n if self.images else 0.0,
        }
