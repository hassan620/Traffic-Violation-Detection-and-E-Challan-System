#!/usr/bin/env python3
"""Step 2 - convert UA-DETRAC (images + XML annotations) to YOLO format.

What it does
  * finds every sequence XML (<sequence name="MVI_xxxxx">) and the matching image
    folder (MVI_xxxxx/img00001.jpg ...) anywhere under --src
  * keeps every Nth frame (consecutive frames at 25 fps are near-duplicates)
  * paints the sequence's "ignored regions" grey: vehicles there are NOT
    labelled, so leaving them visible would teach the model they are background
  * maps vehicle_type: car/van -> LTV, bus/others -> HTV (UA-DETRAC has no bikes)
  * writes data/interim/uadetrac/{images,labels}/ + groups.csv (group = sequence)

    python scripts/02_prepare_uadetrac.py --src data/raw/UA-DETRAC --every 10 --max-images 6000
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
from tqdm import tqdm  # noqa: E402

from wld.classes import CLASS_ID, CLASSES, UADETRAC_MAP, map_name  # noqa: E402
from wld.dataio import write_groups, write_label, xyxy_to_yolo  # noqa: E402

GREY = (114, 114, 114)


def find_sequence_xmls(src: Path) -> dict:
    found = {}
    for p in src.rglob("*.xml"):
        with open(p, errors="ignore", encoding="utf-8") as f:
            head = f.read(400)
        m = re.search(r"<sequence\s+name=\"([^\"]+)\"", head)
        if m:
            found.setdefault(m.group(1), p)
    return found


def find_image_dirs(src: Path, names) -> dict:
    names, dirs = set(names), {}
    for d in src.rglob("*"):
        if d.is_dir() and d.name in names and d.name not in dirs and any(d.glob("*.jpg")):
            dirs[d.name] = d
    return dirs


def parse_sequence(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    ignored = []
    reg = root.find("ignored_region")
    if reg is not None:
        for b in reg.iter("box"):
            ignored.append(tuple(float(b.get(k)) for k in ("left", "top", "width", "height")))
    frames = {}
    for fr in root.iter("frame"):
        targets = []
        for tg in fr.iter("target"):
            b, attr = tg.find("box"), tg.find("attribute")
            if b is None:
                continue
            vt = attr.get("vehicle_type") if attr is not None else None
            l, t, w, h = (float(b.get(k)) for k in ("left", "top", "width", "height"))
            targets.append((vt, l, t, l + w, t + h))
        frames[int(fr.get("num"))] = targets
    return ignored, frames


def frame_index(img_dir: Path) -> dict:
    idx = {}
    for p in img_dir.glob("*.jpg"):
        digits = re.sub(r"\D", "", p.stem)
        if digits:
            idx[int(digits)] = p
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=ROOT / "data/raw/UA-DETRAC")
    ap.add_argument("--out", type=Path, default=ROOT / "data/interim/uadetrac")
    ap.add_argument("--every", type=int, default=10, help="keep every Nth frame of each sequence")
    ap.add_argument("--max-images", type=int, default=6000, help="random cap after sampling (0 = no cap)")
    ap.add_argument("--min-box", type=float, default=8, help="drop boxes smaller than this (pixels)")
    ap.add_argument("--only-train", action="store_true", help="use only XMLs whose path contains 'train'")
    ap.add_argument("--no-mask", action="store_true", help="do not grey out ignored regions")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    xmls = find_sequence_xmls(a.src)
    if a.only_train:
        xmls = {k: v for k, v in xmls.items() if "train" in str(v).lower()}
    if not xmls:
        sys.exit(f"No UA-DETRAC sequence XML files under {a.src}. Extract DETRAC-Annos (XML) there, "
                 "or run 01_inspect_dataset.py to see what you have.")
    dirs = find_image_dirs(a.src, xmls)
    missing = sorted(set(xmls) - set(dirs))
    print(f"{len(xmls)} annotated sequences, {len(dirs)} with images" + (f" ({len(missing)} without images)" if missing else ""))
    if not dirs:
        sys.exit("No image folders (e.g. MVI_20011/img00001.jpg) found. Extract DETRAC-Images under --src.")

    tasks, ignored_by_seq = [], {}
    for seq in sorted(dirs):
        ignored, frames = parse_sequence(xmls[seq])
        ignored_by_seq[seq] = ignored
        idx = frame_index(dirs[seq])
        for num in sorted(frames):
            if (num - 1) % a.every == 0 and num in idx:
                tasks.append((seq, num, idx[num], frames[num]))
    random.Random(a.seed).shuffle(tasks)
    if a.max_images and len(tasks) > a.max_images:
        tasks = tasks[: a.max_images]
    print(f"Writing {len(tasks)} frames to {a.out}")

    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    counts, dropped = Counter(), Counter()

    def work(task):
        seq, num, img_path, targets = task
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        h, w = img.shape[:2]
        if not a.no_mask:
            for l, t, bw, bh in ignored_by_seq[seq]:
                cv2.rectangle(img, (int(l), int(t)), (int(l + bw), int(t + bh)), GREY, -1)
        rows, local_drop = [], Counter()
        for vt, x1, y1, x2, y2 in targets:
            cls = map_name(vt, UADETRAC_MAP) if vt else None
            if cls is None:
                local_drop[vt] += 1
                continue
            yb = xyxy_to_yolo(x1, y1, x2, y2, w, h, a.min_box)
            if yb:
                rows.append((CLASS_ID[cls], *yb))
        name = f"uadetrac_{seq}_img{num:05d}"
        cv2.imwrite(str(a.out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        write_label(a.out / "labels" / f"{name}.txt", rows)
        return name, seq, rows, local_drop

    groups = []
    with ThreadPoolExecutor(a.workers) as ex:
        for res in tqdm(ex.map(work, tasks), total=len(tasks), desc="UA-DETRAC"):
            if res is None:
                continue
            name, seq, rows, local_drop = res
            groups.append((f"images/{name}.jpg", seq, "uadetrac"))
            counts.update(CLASSES[r[0]] for r in rows)
            dropped.update(local_drop)
    write_groups(a.out / "groups.csv", sorted(groups))
    print(f"Done: {len(groups)} images, boxes per class: {dict(counts)}")
    if dropped:
        print(f"Unmapped vehicle types dropped: {dict(dropped)}  (edit UADETRAC_MAP in wld/classes.py if needed)")


if __name__ == "__main__":
    main()
