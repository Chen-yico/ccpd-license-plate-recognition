"""训练车牌角点回归模型。"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpr.corners import train_corners
from lpr.paths import data_root


def load_meta(root):
    rows = []
    with (root / "meta.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def original(rows, split):
    return [r for r in rows if r["split"] == split and not r["augmented"]]


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    root = data_root()
    rows = load_meta(root)
    train_rows = original(rows, "train")
    val_rows = original(rows, "val")
    info = train_corners(train_rows, val_rows, root / "models" / "corners.pt", epochs=12)
    (root / "models" / "corners.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    main()
