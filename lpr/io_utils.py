import cv2
import numpy as np


def imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, image, quality=92):
    path = str(path)
    ext = ".jpg" if not path.lower().endswith((".jpg", ".jpeg", ".png")) else path[path.rfind(".") :]
    ok, buf = cv2.imencode(ext, image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"编码图片失败: {path}")
    buf.tofile(path)
