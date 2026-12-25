"""Install the pinned GitHub Release in a fresh checkout without replacing local models."""
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "ccpd-models-v1.0.0.zip"
URL = "https://github.com/Chen-yico/ccpd-license-plate-recognition/releases/download/v1.0.0/" + NAME
SHA256 = "42a9530a938769bcc9c2e3e563562a03133730c3a177bda27c15794450b8ba4b"
FILES = ("models/manifest.json", "models/corners.pt", "models/plate_cnn.pt",
         "models/hog_svm.joblib", "models/yolov8n_plate.pt", "results.json")


def install():
    dest = ROOT / "data/full"
    if all((dest / name).is_file() for name in FILES):
        return
    if (dest / "results.json").exists() or any((dest / "models").glob("*")):
        raise SystemExit("Local data/full is incomplete. Back up your models before installing the release.")
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = ROOT / NAME
        if not archive.exists():
            print("Downloading pretrained models from GitHub (15 MB)...", flush=True)
            archive = Path(tmp) / NAME
            with urllib.request.urlopen(URL, timeout=90) as src, archive.open("wb") as out:
                shutil.copyfileobj(src, out)
        with archive.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != SHA256:
                raise SystemExit("Model checksum mismatch. Download the original ZIP from " + URL)
        with zipfile.ZipFile(archive) as package:
            for name in FILES:
                package.extract("data/full/" + name, tmp)
        dest.mkdir(exist_ok=True)
        for name in FILES:
            target = dest / name
            target.parent.mkdir(exist_ok=True)
            (Path(tmp) / "data/full" / name).rename(target)
    print("Models installed.")


if __name__ == "__main__":
    try:
        install()
    except (OSError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"{exc}\nDownload {URL} next to run.bat and retry.") from exc
