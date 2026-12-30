#!/usr/bin/env python3
"""Step 15 - turn an image dataset (frame sequences) into test videos.

Use this when you have NO recorded video yet: UA-DETRAC ships every sequence as
numbered images (MVI_xxxxx/img00001.jpg, ...). This script stitches such a
folder into an .mp4 that steps 10-14 and the dashboard can use like any video.

    # one sequence folder -> data/raw/test_videos/MVI_40701.mp4
    python scripts/15_images_to_video.py --src data/raw/UA-DETRAC/DETRAC-Images/MVI_40701

    # a folder that contains many sequence folders: convert the first 3
    python scripts/15_images_to_video.py --src data/raw/UA-DETRAC/DETRAC-Images --count 3

    # any folder of ordered images from another dataset (set its real frame rate)
    python scripts/15_images_to_video.py --src D:/my_images --fps 30

UA-DETRAC is 25 fps (the default). The violation timer depends on the frame
rate, so pass the real fps of your image set.

If a sequence was already used for TRAINING (it appears in data/interim/*/groups.csv)
a warning is printed: results on it look better than they really are.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from wld.dataio import read_groups  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def find_sequences(src: Path) -> list[Path]:
    """The folder itself if it holds images, else every sub-folder (any depth) that does."""
    if images_in(src):
        return [src]
    found = sorted({p.parent for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS})
    return found


def split_groups() -> tuple[set[str], set[str]]:
    """Sequences with frames in data/dataset/train.txt, and those only in val.txt.

    Every prepared sequence is in data/interim, but only the train list was
    trained on; val sequences were only used to pick the best epoch.
    """
    name_to_group = {}
    for g in (ROOT / "data" / "interim").glob("*/groups.csv"):
        try:
            name_to_group.update({Path(r["image"]).name: r["group"] for r in read_groups(g)})
        except Exception:
            pass

    def groups(list_name: str) -> set[str]:
        p = ROOT / "data" / "dataset" / list_name
        if not p.exists():
            return set()
        names = (re.split(r"[\\/]", l.strip())[-1] for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
        return {name_to_group[n] for n in names if n in name_to_group}

    train = groups("train.txt")
    return train, groups("val.txt") - train


def status(name: str, train: set[str], val: set[str]) -> str:
    if name in train:
        return "  [TRAINED ON: results will look optimistic, don't use for testing]"
    if name in val:
        return "  [validation only: OK for testing, mention it in the report]"
    return "  [unseen]" if train else ""


def convert(seq: Path, out_dir: Path, fps: float, max_frames: int, note: str) -> Path | None:
    imgs = images_in(seq)
    if max_frames > 0:
        imgs = imgs[:max_frames]
    first = cv2.imread(str(imgs[0]))
    if first is None:
        print(f"  skipped {seq.name}: cannot read {imgs[0].name}")
        return None
    h, w = first.shape[:2]
    out = out_dir / f"{seq.name}.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        print(f"  skipped {seq.name}: cannot create {out}")
        return None
    n = 0
    for p in imgs:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)
        n += 1
    writer.release()
    print(f"  {out}  ({n} frames, {n / fps:.1f} s at {fps:g} fps, {w}x{h}){note}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="folder of images, or a folder containing sequence folders")
    ap.add_argument("--out", type=Path, default=ROOT / "data/raw/test_videos")
    ap.add_argument("--fps", type=float, default=25.0, help="frame rate of the image set (UA-DETRAC = 25)")
    ap.add_argument("--count", type=int, default=0, help="convert only the first N sequences (0 = all found)")
    ap.add_argument("--max-frames", type=int, default=0, help="use only the first N frames of each sequence (0 = all)")
    ap.add_argument("--list", action="store_true", help="only list the sequences found, convert nothing")
    a = ap.parse_args()

    if not a.src.exists():
        sys.exit(f"{a.src} does not exist.")
    seqs = find_sequences(a.src)
    if not seqs:
        sys.exit(f"No images (.jpg/.png/.bmp) found under {a.src}")
    if a.count > 0:
        seqs = seqs[: a.count]
    train, val = split_groups()
    print(f"{len(seqs)} sequence(s) found under {a.src}")
    if a.list:
        for s in seqs:
            print(f"  {s.name}  ({len(images_in(s))} images){status(s.name, train, val)}")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    made = [p for s in seqs if (p := convert(s, a.out, a.fps, a.max_frames, status(s.name, train, val)))]
    print(f"\nDone: {len(made)} video(s) in {a.out}")
    print("Next: python scripts/10_draw_lanes.py --source <one of these videos>")


if __name__ == "__main__":
    main()
