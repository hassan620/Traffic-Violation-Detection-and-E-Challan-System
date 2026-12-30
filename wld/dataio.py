"""YOLO label files, image listing and file-name conventions."""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg"}

# Roboflow renames "cam1__f000120.jpg" to "cam1__f000120_jpg.rf.<hash>.jpg"
_ROBOFLOW_SUFFIX = re.compile(r"_(jpg|jpeg|png|bmp|webp)\.rf\.[0-9A-Za-z]+$", re.IGNORECASE)
# Frames written by 04_extract_frames.py are named "<video>__f<frame>.jpg"
_FRAME_NAME = re.compile(r"^(?P<video>.+?)__f(?P<frame>\d+)$")


def list_images(root: Path, recursive: bool = True) -> list[Path]:
    root = Path(root)
    it = root.rglob("*") if recursive else root.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMG_EXTS)


def list_videos(path: Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def original_stem(stem: str) -> str:
    """Undo the renaming done by Roboflow exports."""
    return _ROBOFLOW_SUFFIX.sub("", stem)


def group_from_stem(stem: str) -> str:
    """The video a frame came from, used to keep a video inside one split."""
    s = original_stem(stem)
    m = _FRAME_NAME.match(s)
    return m.group("video") if m else s


def frame_from_stem(stem: str) -> int | None:
    m = _FRAME_NAME.match(original_stem(stem))
    return int(m.group("frame")) if m else None


def xyxy_to_yolo(x1, y1, x2, y2, w, h, min_size=4.0):
    """Pixel corners -> normalised (cx, cy, bw, bh); None if too small after clipping."""
    x1, x2 = max(0.0, min(float(x1), w)), max(0.0, min(float(x2), w))
    y1, y2 = max(0.0, min(float(y1), h)), max(0.0, min(float(y2), h))
    bw, bh = x2 - x1, y2 - y1
    if bw < min_size or bh < min_size:
        return None
    return (x1 + bw / 2) / w, (y1 + bh / 2) / h, bw / w, bh / h


def yolo_to_xyxy(cx, cy, bw, bh, w, h):
    return (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h


def write_label(path: Path, rows) -> None:
    """rows: iterable of (class_id, cx, cy, bw, bh). An empty file = no vehicles."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{int(c)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for c, cx, cy, bw, bh in rows), encoding="utf-8")


def read_label(path: Path) -> list[tuple]:
    """Read a YOLO label file. Polygon rows (segmentation exports) become boxes."""
    rows = []
    path = Path(path)
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c, vals = int(float(parts[0])), [float(v) for v in parts[1:]]
        if len(vals) == 4:
            rows.append((c, *vals))
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs, ys = vals[0::2], vals[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            rows.append((c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return rows


def label_path_for(img: Path) -> Path:
    """Ultralytics convention: .../images/x.jpg -> .../labels/x.txt"""
    parts = list(Path(img).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return Path(img).with_suffix(".txt")


def list_entry(img: Path, list_dir: Path) -> str:
    """Path line for a train/val/test list. './'-relative lines are resolved by
    Ultralytics from the list's folder, so data/ can be moved (e.g. to Colab)."""
    try:
        return "./" + Path(os.path.relpath(img, list_dir)).as_posix()
    except ValueError:  # different drive on Windows
        return str(img)


def read_image_list(txt: Path) -> list[Path]:
    txt = Path(txt)
    lines = [l.strip() for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [(txt.parent / l[2:]).resolve() if l.startswith("./") else Path(l) for l in lines]


def split_images(data_yaml: Path, split: str) -> list[Path]:
    """Images of one split of a YOLO data.yaml (list file or folder)."""
    import yaml

    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    base = Path(cfg["path"]) if cfg.get("path") else Path(data_yaml).parent
    entry = base / cfg[split]
    return read_image_list(entry) if entry.is_file() else list_images(entry)


def write_groups(path: Path, rows) -> None:
    """groups.csv: image path (relative to the source folder), group, source."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "group", "source"])
        w.writerows(rows)


def read_groups(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
