#!/usr/bin/env python3
"""Step 7 - merge all prepared sources into one YOLO dataset with clean splits.

Split policy
  * your own data ("own"): 70/20/10 train/val/test, split BY VIDEO so frames of
    one video never appear in two splits. With fewer than 3 videos, each video
    is cut into time blocks (first 70% / next 20% / last 10% of its frames).
  * public data (UA-DETRAC, MIO-TCD): training only, so validation and test
    measure performance on YOUR roads. Without own data yet, public data is
    split 80/10/10 train/val/test BY SEQUENCE (--public-split group, default) so
    the pipeline can still be tried with a clean, held-out test set.
    (Before this change it was 90/10 train/val, also by sequence, with no test set.
    models/best.pt was trained with that split: its lists are the train.txt / val.txt
    made by --public-test 0, so keep a copy of data/dataset before building a new one.)

Outputs in data/dataset/: train.txt val.txt test.txt, data.yaml (all sources),
own_only.yaml (own data only: used for stage-2 fine-tuning and evaluation),
stats.json and preview/ images with boxes drawn (check them!).

    python scripts/07_build_dataset.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import yaml  # noqa: E402

from wld.classes import CLASSES  # noqa: E402
from wld.dataio import frame_from_stem, label_path_for, list_entry, read_groups, read_label, yolo_to_xyxy  # noqa: E402

SPLITS = ("train", "val", "test")
BOX_COLORS = [(255, 160, 0), (60, 200, 60), (0, 0, 255)]


def split_by_group(rows, fractions, rng):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    fr = dict(zip(SPLITS, fractions))
    out = {s: [] for s in SPLITS}
    if len(groups) >= 3:
        names = list(groups)
        rng.shuffle(names)
        names.sort(key=lambda g: -len(groups[g]))
        total = len(rows)
        for g in names:  # give each group to the split furthest below its target
            s = max(SPLITS, key=lambda s: fr[s] * total - len(out[s]) if fr[s] > 0 else -1e9)
            out[s].extend(groups[g])
        for s in SPLITS:  # every split with a non-zero share gets at least one video
            if fr[s] > 0 and not out[s]:
                donor = max(SPLITS, key=lambda d: len({r["group"] for r in out[d]}))
                smallest = min({r["group"] for r in out[donor]}, key=lambda g: len(groups[g]))
                out[s] = [r for r in out[donor] if r["group"] == smallest]
                out[donor] = [r for r in out[donor] if r["group"] != smallest]
        return out
    # few videos: contiguous time blocks inside each video
    for g, items in groups.items():
        items.sort(key=lambda r: (frame_from_stem(Path(r["image"]).stem) or 0, r["image"]))
        n = len(items)
        a, b = round(n * fr["train"]), round(n * (fr["train"] + fr["val"]))
        out["train"] += items[:a]
        out["val"] += items[a:b]
        out["test"] += items[b:]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interim", type=Path, default=ROOT / "data/interim")
    ap.add_argument("--out", type=Path, default=ROOT / "data/dataset")
    ap.add_argument("--sources", nargs="*", default=None, help="default: every folder in --interim with groups.csv")
    ap.add_argument("--own-split", nargs=3, type=float, default=[0.7, 0.2, 0.1])
    ap.add_argument("--public-val", type=float, default=0.1, help="val share of public data when there is no own data")
    ap.add_argument("--public-test", type=float, default=0.1,
                    help="test share of public data when there is no own data (0 = no test split)")
    ap.add_argument("--public-split", choices=["group", "image"], default="group",
                    help="group (default): whole UA-DETRAC sequences go to ONE split, so val/test frames never come from a "
                         "sequence seen in training. image: random image split, only for comparison (leaky: neighbouring frames of the "
                         "same sequence land in train and val, results look too good)")
    ap.add_argument("--previews", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    srcs = a.sources or sorted(p.name for p in a.interim.iterdir() if (p / "groups.csv").exists())
    if not srcs:
        sys.exit(f"No prepared sources in {a.interim}. Run steps 2, 3 and/or 6 first.")
    rows_by_src = {}
    for s in srcs:
        rows = read_groups(a.interim / s / "groups.csv")
        ok = []
        for r in rows:
            img = (a.interim / s / r["image"]).resolve()
            if img.exists() and label_path_for(img).exists():
                r["path"] = str(img)
                ok.append(r)
        rows_by_src[s] = ok
        print(f"source {s:10s}: {len(ok)} images, {len({r['group'] for r in ok})} groups")

    own = [s for s in srcs if s.startswith("own")]
    public = [s for s in srcs if s not in own]
    final = {s: [] for s in SPLITS}
    own_only = {s: [] for s in SPLITS}
    for s in own:
        parts = split_by_group(rows_by_src[s], a.own_split, rng)
        for k in SPLITS:
            final[k] += parts[k]
            own_only[k] += parts[k]
    for s in public:
        if own:
            final["train"] += rows_by_src[s]
        else:
            fr = [1 - a.public_val - a.public_test, a.public_val, a.public_test]
            if a.public_split == "group":
                parts = split_by_group(rows_by_src[s], fr, rng)
            else:  # random images (leaky for video frames)
                rows = list(rows_by_src[s])
                rng.shuffle(rows)
                n_val, n_test = round(len(rows) * fr[1]), round(len(rows) * fr[2])
                parts = {"val": rows[:n_val], "test": rows[n_val:n_val + n_test], "train": rows[n_val + n_test:]}
            for k in SPLITS:
                final[k] += parts[k]
    if not final["val"]:
        sys.exit("Validation split is empty: add more data.")

    a.out.mkdir(parents=True, exist_ok=True)
    names = {i: c for i, c in enumerate(CLASSES)}

    def write(prefix, parts):
        for k in SPLITS:
            (a.out / f"{prefix}{k}.txt").write_text("".join(list_entry(Path(r["path"]), a.out.resolve()) + "\n" for r in parts[k]), encoding="utf-8")
        # no "path:" key -> Ultralytics uses this yaml's folder, so data/ stays portable
        cfg = {"train": f"{prefix}train.txt", "val": f"{prefix}val.txt"}
        cfg["test"] = f"{prefix}test.txt" if parts["test"] else f"{prefix}val.txt"
        cfg["names"] = names
        return cfg

    (a.out / "data.yaml").write_text(yaml.safe_dump(write("", final), sort_keys=False), encoding="utf-8")
    if own:
        (a.out / "own_only.yaml").write_text(yaml.safe_dump(write("own_", own_only), sort_keys=False), encoding="utf-8")

    stats = {}
    print(f"\n{'split':6s} {'images':>7s} " + " ".join(f"{c:>7s}" for c in CLASSES) + "   sources")
    for k in SPLITS:
        inst = Counter()
        for r in final[k]:
            inst.update(CLASSES[c] for c, *_ in read_label(label_path_for(Path(r["path"]))) if 0 <= c < len(CLASSES))
        src = Counter(r["source"] for r in final[k])
        stats[k] = {"images": len(final[k]), "instances": dict(inst), "sources": dict(src)}
        print(f"{k:6s} {len(final[k]):7d} " + " ".join(f"{inst[c]:7d}" for c in CLASSES) + f"   {dict(src)}")
    (a.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    warn = [c for c in CLASSES if stats["train"]["instances"].get(c, 0) < 100]
    if warn:
        print(f"WARNING: fewer than 100 training boxes for {warn} - label more of these.")
    if own and stats["test"]["images"] < 30:
        print("WARNING: own test split has under 30 images - results will be noisy.")

    prev = a.out / "preview"
    prev.mkdir(exist_ok=True)
    for old in prev.glob("*.jpg"):
        old.unlink()
    for r in rng.sample(final["train"], min(a.previews, len(final["train"]))):
        img = cv2.imread(r["path"])
        if img is None:
            continue
        h, w = img.shape[:2]
        for c, cx, cy, bw, bh in read_label(label_path_for(Path(r["path"]))):
            x1, y1, x2, y2 = map(int, yolo_to_xyxy(cx, cy, bw, bh, w, h))
            col = BOX_COLORS[c % 3]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, CLASSES[c], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        cv2.imwrite(str(prev / f"{r['source']}_{Path(r['path']).stem}.jpg"), img)
    print(f"\nWrote {a.out / 'data.yaml'}" + (f" and {a.out / 'own_only.yaml'}" if own else ""))
    print(f"Check the box previews in {prev} before training.")


if __name__ == "__main__":
    main()
