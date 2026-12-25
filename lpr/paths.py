import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "ccpd_raw"
RAW_DIRS = [
    ROOT / "data" / "ccpd_30k",
    ROOT / "data" / "ccpd_raw",
]
PROCESSED_TARGET = ROOT / "data" / "processed"
FULL_TARGET = ROOT / "data" / "full"
FONT_PATH = Path(r"C:\Windows\Fonts\simhei.ttf")
REFERENCE_RESULTS = ROOT / "data" / "results.json"


def data_root() -> Path:
    """只读写本项目的训练产物，避免复用其他项目的目录联接。"""
    return FULL_TARGET if os.getenv("LPR_PROFILE") == "full" else PROCESSED_TARGET


RESULTS_PATH = data_root() / "results.json"
