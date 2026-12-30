#!/usr/bin/env python3
"""Step 1 - look inside a downloaded dataset before converting it.

Prints the folder tree (with file counts), a sample XML/CSV/label file and an
image size, so you can confirm the layout the converters expect.

    python scripts/01_inspect_dataset.py data/raw/UA-DETRAC
    python scripts/01_inspect_dataset.py data/raw/MIO-TCD-Localization
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wld.dataio import IMG_EXTS  # noqa: E402

ARCHIVES = {".zip", ".tar", ".gz", ".tgz", ".rar", ".7z"}


def tree(path: Path, depth: int, max_depth: int, max_dirs: int = 12):
    dirs = sorted(p for p in path.iterdir() if p.is_dir())
    files = [p for p in path.iterdir() if p.is_file()]
    exts = Counter(p.suffix.lower() for p in files)
    ext_txt = ", ".join(f"{n} {e or 'no-ext'}" for e, n in exts.most_common(4))
    print(f"{'  ' * depth}{path.name}/  [{len(dirs)} dirs{', ' + ext_txt if ext_txt else ''}]")
    if depth < max_depth:
        for d in dirs[:max_dirs]:
            tree(d, depth + 1, max_depth, max_dirs)
        if len(dirs) > max_dirs:
            print(f"{'  ' * (depth + 1)}... {len(dirs) - max_dirs} more folders")


def head(path: Path, n: int):
    print(f"\n--- first lines of {path} ---")
    with open(path, errors="replace", encoding="utf-8") as f:
        for _ in range(n):
            line = f.readline()
            if not line:
                break
            print("  " + line.rstrip()[:200])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--depth", type=int, default=3)
    a = ap.parse_args()
    if not a.path.exists():
        sys.exit(f"not found: {a.path}")

    archives = [p for p in a.path.rglob("*") if p.suffix.lower() in ARCHIVES]
    if archives:
        print("Archives found - extract these first:")
        for p in archives[:20]:
            print(f"  {p}  ({p.stat().st_size / 1e9:.2f} GB)")
        print()

    tree(a.path, 0, a.depth)
    all_files = [p for p in a.path.rglob("*") if p.is_file()]
    counts = Counter(p.suffix.lower() for p in all_files)
    print("\nFile types:", ", ".join(f"{e or 'no-ext'}: {n}" for e, n in counts.most_common(10)))

    xml = next((p for p in all_files if p.suffix.lower() == ".xml"), None)
    csvf = next((p for p in all_files if p.suffix.lower() == ".csv"), None)
    txt = next((p for p in all_files if p.suffix.lower() == ".txt" and p.stat().st_size > 0), None)
    yml = next((p for p in all_files if p.suffix.lower() in {".yaml", ".yml"}), None)
    for f, n in ((xml, 25), (csvf, 8), (txt, 5), (yml, 20)):
        if f:
            head(f, n)
    img = next((p for p in all_files if p.suffix.lower() in IMG_EXTS), None)
    if img:
        from PIL import Image

        with Image.open(img) as im:
            print(f"\nSample image: {img}  size={im.size}")


if __name__ == "__main__":
    main()
