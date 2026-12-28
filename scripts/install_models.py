"""Install missing release files, including upgrades from v1.0.0."""
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "v1.1.0"
NAME = f"ccpd-models-{VERSION}.zip"
URL = f"https://github.com/Chen-yico/ccpd-license-plate-recognition/releases/download/{VERSION}/{NAME}"
SHA256 = "95c15dcddc1b7792f4b243d6f89b594faa4d20cd3bf2cf8e7c4f5b6595cb52f0"
FILES = ("models/manifest.json", "models/corners.pt", "models/plate_cnn.pt",
         "models/hog_svm.joblib", "models/yolov8n_plate.pt", "results.json",
         "models/yellow_det.pt", "models/yellow_ocr.pt", "models/province.pt",
         "models/clpr.pt", "yellow/comparison.json", "clpr/scenes.json")


def install():
    dest = ROOT / "data/full"
    missing = [name for name in FILES if not (dest / name).is_file()]
    if not missing:
        return
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = ROOT / NAME
        if not archive.exists():
            print(f"Downloading {VERSION} pretrained models from GitHub (31 MB)...", flush=True)
            archive = Path(tmp) / NAME
            with urllib.request.urlopen(URL, timeout=90) as src, archive.open("wb") as out:
                shutil.copyfileobj(src, out)
        with archive.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != SHA256:
                raise SystemExit("Model checksum mismatch. Download the original ZIP from " + URL)
        with zipfile.ZipFile(archive) as package:
            for name in missing:
                package.extract("data/full/" + name, tmp)
        dest.mkdir(exist_ok=True)
        for name in missing:
            target = dest / name
            target.parent.mkdir(exist_ok=True)
            (Path(tmp) / "data/full" / name).rename(target)
    print(f"Installed {len(missing)} missing files for {VERSION}.")


if __name__ == "__main__":
    try:
        install()
    except (OSError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"{exc}\nDownload {URL} next to run.bat and retry.") from exc
