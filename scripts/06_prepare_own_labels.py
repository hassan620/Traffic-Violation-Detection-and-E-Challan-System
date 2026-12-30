#!/usr/bin/env python3
"""Step 6 - import your labelled frames (Roboflow / CVAT / any YOLO export).

What it does
  * reads class names from the export (data.yaml, classes.txt or obj.names) and
    maps them to Bike/LTV/HTV by NAME - Roboflow sorts classes alphabetically
    (Bike, HTV, LTV), so ids are always remapped, never trusted
  * finds each image's label file (images/ -> labels/, or next to the image)
  * converts polygon labels to boxes
  * ignores the export's own train/valid/test split (step 7 re-splits by video)
  * undoes Roboflow's renaming so frames keep their video name (group)

    python scripts/06_prepare_own_labels.py --src data/raw/roboflow_export
    python scripts/06_prepare_own_labels.py --src some_yolo_dataset --map "truck:HTV,minivan:LTV" --name other
"""
from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from wld.classes import CLASS_ID, CLASSES, OWN_NAME_MAP, map_name  # noqa: E402
from wld.dataio import group_from_stem, label_path_for, list_images, original_stem, read_label, write_groups, write_label  # noqa: E402


def read_names(src: Path) -> list[str]:
    for p in sorted(src.rglob("*.yaml")) + sorted(src.rglob("*.yml")):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        names = cfg.get("names") if isinstance(cfg, dict) else None
        if isinstance(names, dict):
            return [names[k] for k in sorted(names, key=int)]
        if isinstance(names, list):
            return names
    for fname in ("classes.txt", "obj.names", "_darknet.labels"):
        for p in src.rglob(fname):
            return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=ROOT / "data/raw/roboflow_export")
    ap.add_argument("--name", default="own", help="source name; 'own' = your data (used for val/test)")
    ap.add_argument("--out", type=Path, default=None, help="default: data/interim/<name>")
    ap.add_argument("--map", default="", help='extra name mapping, e.g. "rickshaw:LTV,loader:HTV"')
    ap.add_argument("--drop-unknown", action="store_true", help="drop classes that map to nothing instead of stopping")
    ap.add_argument("--keep-unlabelled", action="store_true", help="images without a label file = no vehicles")
    a = ap.parse_args()
    out = a.out or ROOT / "data/interim" / a.name

    names = read_names(a.src)
    if not names:
        sys.exit("No class names found (data.yaml / classes.txt / obj.names) in the export.")
    mapping = dict(OWN_NAME_MAP)
    for pair in filter(None, a.map.split(",")):
        k, v = pair.split(":")
        mapping[k.strip().lower()] = v.strip()
    id_map, unknown = {}, []
    for i, n in enumerate(names):
        cls = map_name(n, mapping)
        if cls in CLASS_ID:
            id_map[i] = CLASS_ID[cls]
        else:
            unknown.append(n)
    print("Class mapping:", {names[i]: CLASSES[c] for i, c in id_map.items()})
    if unknown and not a.drop_unknown:
        sys.exit(f"Unknown class names {unknown}: add them with --map \"name:LTV,...\" or use --drop-unknown")

    imgs = list_images(a.src)
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir(parents=True)
    groups, counts, used_names = [], Counter(), set()
    no_label = 0
    for p in imgs:
        lab = label_path_for(p)
        if not lab.exists():
            lab = p.with_suffix(".txt")
        if not lab.exists() and not a.keep_unlabelled:
            no_label += 1
            continue
        rows = [(id_map[c], cx, cy, w, h) for c, cx, cy, w, h in read_label(lab) if c in id_map]
        stem = original_stem(p.stem)
        name, k = stem, 1
        while name in used_names:
            name, k = f"{stem}_{k}", k + 1
        used_names.add(name)
        shutil.copy2(p, out / "images" / f"{name}{p.suffix.lower()}")
        write_label(out / "labels" / f"{name}.txt", rows)
        groups.append((f"images/{name}{p.suffix.lower()}", group_from_stem(stem), a.name))
        counts.update(CLASSES[r[0]] for r in rows)
    write_groups(out / "groups.csv", sorted(groups))
    n_groups = len({g for _, g, _ in groups})
    print(f"Imported {len(groups)} images from {n_groups} video(s) -> {out}; boxes per class: {dict(counts)}")
    if no_label:
        print(f"Skipped {no_label} images without a label file (use --keep-unlabelled if they truly have no vehicles)")
    if n_groups < 3:
        print("Note: fewer than 3 videos - step 7 will split each video by time blocks instead.")


if __name__ == "__main__":
    main()
