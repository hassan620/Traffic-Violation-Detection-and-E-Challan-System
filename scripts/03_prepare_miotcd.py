#!/usr/bin/env python3
"""Step 3 - convert MIO-TCD Localization (images + gt_train.csv) to YOLO format.

What it does
  * finds the ground-truth CSV (gt_train.csv) and the training images under --src
    CSV rows: image_id, label, x1, y1, x2, y2   (a score column is tolerated)
  * maps labels: motorcycle -> Bike; car/pickup_truck/work_van -> LTV;
    bus/articulated_truck/single_unit_truck -> HTV; bicycle/pedestrian/
    non_motorized_vehicle are dropped
  * skips images containing "motorized_vehicle" (unnamed vehicle: unlabelled
    vehicles would be learnt as background)
  * samples up to --max-images, favouring images with Bike/HTV (rarer classes)
  * writes data/interim/miotcd/{images,labels}/ + groups.csv

    python scripts/03_prepare_miotcd.py --src data/raw/MIO-TCD-Localization --max-images 8000
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from wld.classes import CLASS_ID, CLASSES, MIOTCD_MAP, MIOTCD_SKIP_IMAGE, map_name, normalise  # noqa: E402
from wld.dataio import IMG_EXTS, write_groups, write_label, xyxy_to_yolo  # noqa: E402


def find_gt_csv(src: Path) -> Path | None:
    exact = sorted(src.rglob("gt_train.csv"))
    if exact:
        return exact[0]
    cands = sorted(p for p in src.rglob("*.csv") if "gt" in p.stem.lower() or "train" in p.stem.lower())
    return cands[0] if cands else None


def read_gt(path: Path) -> dict:
    boxes = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            row = [c.strip() for c in row if c.strip() != ""]
            if len(row) < 6:
                continue
            try:
                coords = [float(v) for v in row[-4:]]
            except ValueError:
                continue  # header
            image_id = Path(row[0]).stem
            boxes[image_id].append((normalise(row[1]), *coords))
    return boxes


def index_images(src: Path) -> dict:
    idx = {}
    for p in src.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            # prefer the train folder when an id exists twice
            if p.stem not in idx or "train" in str(p.parent).lower():
                idx[p.stem] = p
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=ROOT / "data/raw/MIO-TCD-Localization")
    ap.add_argument("--out", type=Path, default=ROOT / "data/interim/miotcd")
    ap.add_argument("--max-images", type=int, default=8000, help="0 = all usable images")
    ap.add_argument("--rare-share", type=float, default=0.6, help="share of the budget for images with Bike/HTV")
    ap.add_argument("--min-box", type=float, default=6)
    ap.add_argument("--keep-empty", action="store_true", help="keep images with no mapped vehicle")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    gt_path = find_gt_csv(a.src)
    if gt_path is None:
        sys.exit(f"No gt_train.csv under {a.src}. Extract MIO-TCD-Localization.tar there "
                 "(run 01_inspect_dataset.py to check).")
    gt = read_gt(gt_path)
    images = index_images(a.src)
    print(f"Ground truth: {gt_path} ({len(gt)} images, {sum(map(len, gt.values()))} boxes); {len(images)} image files found")

    # match ids that may differ only in zero padding
    by_int = {int(k): v for k, v in images.items() if k.isdigit()}
    usable, skipped, dropped = [], Counter(), Counter()
    for image_id, items in gt.items():
        path = images.get(image_id) or (by_int.get(int(image_id)) if image_id.isdigit() else None)
        if path is None:
            skipped["image file missing"] += 1
            continue
        if any(lbl in MIOTCD_SKIP_IMAGE for lbl, *_ in items):
            skipped["contains motorized_vehicle"] += 1
            continue
        mapped = []
        for lbl, x1, y1, x2, y2 in items:
            cls = map_name(lbl, MIOTCD_MAP)
            if cls is None:
                dropped[lbl] += 1
            else:
                mapped.append((cls, x1, y1, x2, y2))
        if not mapped and not a.keep_empty:
            skipped["no target vehicle"] += 1
            continue
        usable.append((image_id, path, mapped))

    rng = random.Random(a.seed)
    rng.shuffle(usable)
    if a.max_images and len(usable) > a.max_images:
        is_rare = lambda u: any(c in ("Bike", "HTV") for c, *_ in u[2])  # noqa: E731
        rare = [u for u in usable if is_rare(u)]
        common = [u for u in usable if not is_rare(u)]
        n_rare = min(len(rare), int(a.max_images * a.rare_share))
        picked = rare[:n_rare] + common[: a.max_images - n_rare]
        # if there are too few common images, top up with more rare ones
        usable = picked + rare[n_rare : n_rare + a.max_images - len(picked)]
    print(f"Using {len(usable)} images; skipped: {dict(skipped)}; dropped labels: {dict(dropped)}")

    (a.out / "images").mkdir(parents=True, exist_ok=True)
    counts = Counter()

    def work(item):
        image_id, path, mapped = item
        with Image.open(path) as im:
            w, h = im.size
        rows = []
        for cls, x1, y1, x2, y2 in mapped:
            yb = xyxy_to_yolo(x1, y1, x2, y2, w, h, a.min_box)
            if yb:
                rows.append((CLASS_ID[cls], *yb))
        name = f"miotcd_{image_id}"
        shutil.copy2(path, a.out / "images" / f"{name}{path.suffix.lower()}")
        write_label(a.out / "labels" / f"{name}.txt", rows)
        return f"images/{name}{path.suffix.lower()}", image_id, rows

    groups = []
    with ThreadPoolExecutor(a.workers) as ex:
        for rel, image_id, rows in tqdm(ex.map(work, usable), total=len(usable), desc="MIO-TCD"):
            groups.append((rel, image_id, "miotcd"))
            counts.update(CLASSES[r[0]] for r in rows)
    write_groups(a.out / "groups.csv", sorted(groups))
    print(f"Done: {len(groups)} images, boxes per class: {dict(counts)}")


if __name__ == "__main__":
    main()
