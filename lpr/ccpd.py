import re

# CCPD 官方字符表顺序（省份、字母不含 I/O、字母+数字）
PROVINCES = list("皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新")
LETTERS = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
DIGITS = list("0123456789")
ADS = LETTERS + DIGITS
CHARS = PROVINCES + LETTERS + DIGITS

SUBSET_NAME = {
    "ccpd_base": "CCPD-Base 标准",
    "ccpd_blur": "CCPD-Blur 模糊",
    "ccpd_challenge": "CCPD-Challenge 挑战",
    "ccpd_db": "CCPD-DB 过曝过暗",
    "ccpd_fn": "CCPD-FN 远近",
    "ccpd_rotate": "CCPD-Rotate 旋转",
    "ccpd_tilt": "CCPD-Tilt 倾斜",
    "ccpd_weather": "CCPD-Weather 天气",
    "ccpd_green": "CCPD-Green 新能源",
    "ccpd_np": "CCPD-NP 新式车牌",
}

_NAME = re.compile(
    r"(?:.*?_)?"
    r"(?P<area>\d+)-(?P<tilt>\d+_\d+)-"
    r"(?P<bbox>\d+[&,]\d+_\d+[&,]\d+)-"
    r"(?P<verts>(?:\d+[&,]\d+_){3}\d+[&,]\d+)-"
    r"(?P<plate>(?:\d+_)*\d+)-(?P<bright>\d+)-(?P<blur>\d+)"
    r"(?:_(?P<subset>ccpd_[a-z0-9]+))?"
)


def _pair(token):
    x, y = token.replace("&", ",").split(",")
    return float(x), float(y)


def decode_plate(index_text):
    ids = [int(x) for x in index_text.split("_")]
    if len(ids) < 7:
        raise ValueError("车牌索引长度不足")
    chars = [PROVINCES[ids[0]], LETTERS[ids[1]]]
    chars.extend(ADS[i] for i in ids[2:])
    return "".join(chars)


def parse_ccpd_name(filename):
    match = _NAME.search(filename)
    if not match:
        raise ValueError("不是 CCPD 文件名")
    b1, b2 = match.group("bbox").split("_")
    x1, y1 = _pair(b1)
    x2, y2 = _pair(b2)
    bbox = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    vertices = [_pair(part) for part in match.group("verts").split("_")]
    if len(vertices) != 4:
        raise ValueError("顶点数量不是 4")
    text = decode_plate(match.group("plate"))
    subset = match.group("subset") or "ccpd_base"
    return {
        "bbox": bbox,
        "vertices": vertices,
        "text": text,
        "subset": subset,
        "group": "base" if subset == "ccpd_base" else "complex",
        "bright": int(match.group("bright")),
        "blur": int(match.group("blur")),
        "tilt": match.group("tilt"),
    }
