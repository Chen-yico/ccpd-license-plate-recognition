from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = Path(r"E:/lprdata")
RAW_DIR = ROOT / "data" / "ccpd_raw"
RAW_DIRS = [
    ROOT / "data" / "ccpd_30k",
    ROOT / "data" / "ccpd_raw",
]
PROCESSED_TARGET = ROOT / "data" / "processed"
FONT_PATH = Path(r"C:\Windows\Fonts\simhei.ttf")
MODELS_DIR = ROOT / "models"
RESULTS_PATH = ROOT / "data" / "results.json"


def data_root() -> Path:
    """训练产物目录。优先走 ASCII 联接，避免 OpenCV 读中文路径失败。"""
    if LINK.exists():
        return LINK
    return PROCESSED_TARGET
