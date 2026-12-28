#!/usr/bin/env python3
"""Step 22 - number-plate reading: how big must a plate be in the picture? (synthetic test, no training)

There is no Pakistani plate footage with labels in this project, so the plate reader (wld/plates.py: pretrained
plate detector + OCR) is tested on synthetic Pakistani-style plates (e.g. LEA-1234, white plate, black border,
optional "PUNJAB" header) placed on a vehicle picture, scaled so that the characters are 6-40 px tall, with blur
and JPEG compression like a real video frame. Result: the share of plates found and read exactly, per character
height. This gives the camera requirement (how close / how much zoom) - it is NOT the accuracy on real Pakistani
plates, which needs labelled local footage.

    python scripts/22_evaluate_plates.py
Outputs: reports/plates/{results.csv, metrics.json, report.md}, reports/plates/examples.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import string
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from wld.plates import PlateReader, clean  # noqa: E402

HEIGHTS = [6, 8, 10, 12, 16, 20, 28, 40]   # character height in px
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]
PREFIX = ["LE", "LH", "IC", "KH", "RI", "FD", "MN", "PS", "AK", "BK", "GA", "SK"]


def random_plate(rng) -> str:
    if rng.random() < 0.7:
        letters = rng.choice(PREFIX) + rng.choice(list(string.ascii_uppercase))
        digits = str(rng.integers(100, 10000))
    else:
        letters = "".join(rng.choice(list(string.ascii_uppercase), 2))
        digits = str(rng.integers(1000, 10000))
    return f"{letters}-{digits}"


def render_plate(text: str, rng, header: bool) -> np.ndarray:
    """Plate at 60 px character height."""
    ch = 60
    font = FONTS[int(rng.integers(len(FONTS)))]
    th = 5 if font == cv2.FONT_HERSHEY_SIMPLEX else 4
    scale = ch / 22.0
    (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
    top = 34 if header else 16
    img = np.full((top + tht + 26, tw + 40, 3), int(rng.integers(225, 250)), np.uint8)
    if rng.random() < 0.3:  # some plates are yellowish
        img[:, :, 0] = (img[:, :, 0] * 0.75).astype(np.uint8)
    cv2.rectangle(img, (3, 3), (img.shape[1] - 4, img.shape[0] - 4), (20, 20, 20), 4)
    if header:
        (hw, hh), _ = cv2.getTextSize("PUNJAB", cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(img, "PUNJAB", ((img.shape[1] - hw) // 2, 8 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 90, 30), 2,
                    cv2.LINE_AA)
    cv2.putText(img, text, (20, top + tht), font, scale, (15, 15, 15), th, cv2.LINE_AA)
    return img


def vehicle_with_plate(plate: np.ndarray, rng) -> np.ndarray:
    """A simple car rear/front (body, window, lights) with the plate on the bumper."""
    pw = plate.shape[1]
    W = int(pw * rng.uniform(3.2, 4.0))
    H = int(W * rng.uniform(0.75, 0.9))
    color = tuple(int(c) for c in rng.integers(30, 220, 3))
    img = np.full((H, W, 3), int(rng.integers(70, 120)), np.uint8)  # road
    cv2.rectangle(img, (int(W * .04), int(H * .08)), (int(W * .96), int(H * .95)), color, -1)
    cv2.rectangle(img, (int(W * .15), int(H * .14)), (int(W * .85), int(H * .45)), (40, 45, 55), -1)  # window
    for x in (int(W * .1), int(W * .78)):
        cv2.rectangle(img, (x, int(H * .55)), (x + int(W * .12), int(H * .63)), (30, 30, 200), -1)  # lights
    y = int(H * .70)
    x = (W - pw) // 2
    ph = plate.shape[0]
    if y + ph < H:
        img[y:y + ph, x:x + pw] = plate
    return img


def degrade(img, char_h: int, rng) -> np.ndarray:
    s = char_h / 60.0
    out = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sigma = rng.uniform(0.3, 0.9)
    out = cv2.GaussianBlur(out, (0, 0), sigma)
    out = np.clip(out + rng.normal(0, 3, out.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 90))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60, help="plates per character height and style")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/plates")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    reader = PlateReader()
    rows, examples, times = [], [], []
    for ch in HEIGHTS:
        for header in (False, True):
            for k in range(a.n):
                text = random_plate(rng)
                img = degrade(vehicle_with_plate(render_plate(text, rng, header), rng), ch, rng)
                t0 = time.perf_counter()
                r = reader.read_vehicle([img])
                times.append(time.perf_counter() - t0)
                truth = clean(text)
                chars = sum(a_ == b_ for a_, b_ in zip(r.text, truth)) / len(truth) if r.text else 0.0
                rows.append({"char_height_px": ch, "header": header, "truth": truth, "read": r.text,
                             "found": r.reads > 0, "exact": r.text == truth, "char_accuracy": round(chars, 3),
                             "confidence": r.confidence, "status": r.status})
                if k == 0 and not header and ch in (8, 12, 20, 40):
                    examples.append((ch, img, r.text or "-"))
    with open(a.out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    per = {}
    for ch in HEIGHTS:
        r = [x for x in rows if x["char_height_px"] == ch]
        sent = [x for x in r if x["status"] == "read"]
        per[ch] = {"plates": len(r), "found": round(float(np.mean([x["found"] for x in r])), 3),
                   "exact": round(float(np.mean([x["exact"] for x in r])), 3),
                   "char_accuracy": round(float(np.mean([x["char_accuracy"] for x in r])), 3),
                   "auto_sent": round(len(sent) / len(r), 3),
                   "wrong_when_auto_sent": round(float(np.mean([not x["exact"] for x in sent])), 3) if sent else None,
                   "exact_with_header": round(float(np.mean([x["exact"] for x in r if x["header"]])), 3),
                   "exact_without_header": round(float(np.mean([x["exact"] for x in r if not x["header"]])), 3)}
    need = next((ch for ch in HEIGHTS if per[ch]["exact"] >= 0.9), None)
    metrics = {"per_char_height": per, "min_char_height_for_90pct_exact": need,
               "ms_per_vehicle_view": round(1000 * float(np.median(times)), 1)}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if examples:  # picture of a few test views with what was read
        tiles = []
        for ch, img, txt in examples:
            t = cv2.resize(img, (360, int(360 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_NEAREST)
            bar = np.full((44, 360, 3), 255, np.uint8)
            cv2.putText(bar, f"{ch}px chars -> {txt}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
            tiles.append(np.vstack([t, bar]))
        hmax = max(x.shape[0] for x in tiles)
        tiles = [np.vstack([x, np.full((hmax - x.shape[0], 360, 3), 255, np.uint8)]) for x in tiles]
        cv2.imwrite(str(a.out / "examples.jpg"), np.hstack(tiles))
    L = ["# Number-plate reading - synthetic size test", "",
         "| Character height (px) | Plates | Plate found | Read exactly | Characters right | Sent automatically | Wrong among sent |",
         "|---|---|---|---|---|---|---|"]
    for ch, s in per.items():
        wrong = "-" if s["wrong_when_auto_sent"] is None else f"{100 * s['wrong_when_auto_sent']:.0f} %"
        L.append(f"| {ch} | {s['plates']} | {100 * s['found']:.0f} % | {100 * s['exact']:.0f} % | "
                 f"{100 * s['char_accuracy']:.0f} % | {100 * s['auto_sent']:.0f} % | {wrong} |")
    L += ["", f"Smallest character height with >= 90 % exact reads: {need} px. "
          f"Time per vehicle view: {metrics['ms_per_vehicle_view']} ms (CPU)."]
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
