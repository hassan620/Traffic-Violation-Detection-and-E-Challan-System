#!/usr/bin/env python3
"""Step 19 - charts for the report / slides from the results of steps 17 and 18.

    python scripts/19_make_charts.py
Writes reports/figures/{violation_f1.png, grace_sweep.png, tracking_by_weather.png} and, when steps 20-22 were
run, {wrong_way.png, speed.png, plates.png}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference categorical palette (fixed order: blue, orange, aqua), light chart surface, text inks
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
OUT = ROOT / "reports/figures"


def read(path):
    if not path.exists():
        sys.exit(f"{path} not found - run step 17 / 18 first.")
    return list(csv.DictReader(open(path, newline="", encoding="utf-8")))


def style(ax, title, subtitle):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=10, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=24)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK2)


def bars(ax, groups, series, values, notes=None):
    """Grouped bars: values[s][g]; thin bars, 2px surface gap, value labels in text ink above each bar."""
    n = len(series)
    width = 0.7 / n
    for si, name in enumerate(series):
        xs = [g + (si - (n - 1) / 2) * width for g in range(len(groups))]
        b = ax.bar(xs, values[si], width * 0.92, color=SERIES[si], label=name, edgecolor=SURFACE, linewidth=1)
        for rect, v in zip(b, values[si]):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g + (f"\n{notes[i]}" if notes else "") for i, g in enumerate(groups)], color=INK)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=n, labelcolor=INK)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})

    # 1) violation F1 per rule set: logic alone, current system, with tracking (all 19 videos)
    rows = read(ROOT / "reports/system/variants.csv")
    pick = [("gt_boxes_no_tracking", "Annotated boxes, no tracking"), ("yolo_no_tracking", "YOLO, no tracking (current)"),
            ("yolo_botsort", "YOLO + tracking (BoT-SORT)")]
    rules = [("configured", "Saved lane rules"), ("htv_banned", "HTV banned in all lanes"), ("bus_lane", "Kerb lane = bus lane")]
    get = {(r["scenario"], r["variant"], r["group"]): r for r in rows}
    vals = [[float(get[(sc, v, "all")]["f1"]) for sc, _ in rules] for v, _ in pick]
    notes = [f"{get[(sc, 'yolo_botsort', 'all')]['true_violations']} true violations" for sc, _ in rules]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    style(ax, "Violation detection F1 by rule set", "19 UA-DETRAC videos (15 never trained on), ground truth from the annotations")
    bars(ax, [l for _, l in rules], [l for _, l in pick], vals, notes)
    fig.tight_layout()
    fig.savefig(OUT / "violation_f1.png", dpi=200)
    plt.close(fig)

    # 2) grace sweep, bus-lane rules (the dense-traffic case)
    rows = [r for r in read(ROOT / "reports/system/grace_sweep.csv") if r["scenario"] == "bus_lane"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    style(ax, "F1 against grace period (kerb lane = bus lane)", "Same grace period for every video")
    ends = []
    for si, (v, label) in enumerate(pick):
        pts = sorted((float(r["grace_s"]), float(r["f1"])) for r in rows if r["variant"] == v)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=SERIES[si], linewidth=2, marker="o", markersize=5, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ends.append([ys[-1], xs[-1], label])
    ends.sort()
    for k in range(1, len(ends)):  # keep end labels at least 0.06 apart so they never overlap
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.06)
    for y, x, label in ends:
        ax.annotate(label, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Grace period (s)", color=INK2)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, max(float(r["grace_s"]) for r in rows) * 1.45)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "grace_sweep.png", dpi=200)
    plt.close(fig)

    # 3) tracking quality by weather (BoT-SORT): MOTA and IDF1 share the 0-1 scale
    rows = [r for r in read(ROOT / "reports/tracking/summary.csv") if r["tracker"] == "botsort"]
    order = ["all", "sunny", "cloudy", "rainy", "night"]
    rows = sorted(rows, key=lambda r: order.index(r["weather"]) if r["weather"] in order else 99)
    groups = [r["weather"].capitalize() if r["weather"] != "all" else "All" for r in rows]
    notes = [f"{r['sequences']} videos" for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    style(ax, "Tracking accuracy by weather (BoT-SORT)", "17 held-out UA-DETRAC sequences, IoU >= 0.5")
    bars(ax, groups, ["MOTA", "IDF1"], [[float(r["MOTA"]) for r in rows], [float(r["IDF1"]) for r in rows]], notes)
    fig.tight_layout()
    fig.savefig(OUT / "tracking_by_weather.png", dpi=200)
    plt.close(fig)

    # 4) wrong-way detection (step 20): held-out clips played backwards
    p = ROOT / "reports/wrong_way/metrics.json"
    if p.exists():
        m = json.loads(p.read_text(encoding="utf-8"))["results"]
        pick = [("gt_tracks", "Annotated tracks\n(perfect tracker)"), ("yolo_botsort", "YOLO + BoT-SORT\n(the system)"),
                ("ablation_pixels", "Pixels instead of\nbox heights")]
        pick = [(k, l) for k, l in pick if k in m]
        held = [m[k]["held-out"] for k, _ in pick]
        vals = [[h["precision"] or 0 for h in held], [h["recall"] or 0 for h in held], [h["f1"] or 0 for h in held]]
        notes = [f"{h['forward_false_alarms']} false alarm{'' if h['forward_false_alarms'] == 1 else 's'}" for h in held]
        fig, ax = plt.subplots(figsize=(9, 4.6))
        style(ax, "Wrong-way detection on held-out videos",
              f"15 clips backwards ({held[0]['true_wrong_way']} wrong-way vehicles); false alarms: the same clips "
              f"forward ({held[0]['minutes']:.1f} min)")
        bars(ax, [l for _, l in pick], ["Precision", "Recall", "F1"], vals, notes)
        fig.tight_layout()
        fig.savefig(OUT / "wrong_way.png", dpi=200)
        plt.close(fig)

    # 5) speed (step 21): synthetic error and steadiness on UA-DETRAC - two panels, each with its own scale
    p = ROOT / "reports/speed/metrics.json"
    if p.exists():
        m = json.loads(p.read_text(encoding="utf-8"))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6))
        syn = m["synthetic"]
        groups = [k.replace("noise ", "box noise ") for k in syn]
        style(a1, "Speed error, synthetic camera", "known speeds 30-120 km/h (mean absolute error, %)")
        n, width = 2, 0.35
        for si, (key, label) in enumerate([("mean_abs_error_pct", "Lane homography"),
                                           ("naive_mean_abs_error_pct", "One metres-per-pixel scale")]):
            xs = [g + (si - 0.5) * width for g in range(len(groups))]
            vals = [syn[k][key] for k in syn]
            b = a1.bar(xs, vals, width * 0.92, color=SERIES[si], label=label, edgecolor=SURFACE, linewidth=1)
            for rect, v in zip(b, vals):
                a1.text(rect.get_x() + rect.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        a1.set_xticks(range(len(groups)))
        a1.set_xticklabels(groups, color=INK)
        a1.set_ylim(0, max(syn[k]["naive_mean_abs_error_pct"] for k in syn) * 1.2)
        a1.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, labelcolor=INK)
        con = m["consistency"]
        groups = [{"annotated": "Annotated tracks", "yolo_botsort": "YOLO + BoT-SORT"}.get(k, k) for k in con]
        style(a2, "Speed steadiness, UA-DETRAC", "CV of one vehicle's speed along its path (lower = steadier)")
        for si, (key, label) in enumerate([("median_cv_homography", "Lane homography"), ("median_cv_pixels", "Pixel speed")]):
            xs = [g + (si - 0.5) * width for g in range(len(groups))]
            vals = [con[k][key] for k in con]
            b = a2.bar(xs, vals, width * 0.92, color=SERIES[si], label=label, edgecolor=SURFACE, linewidth=1)
            for rect, v in zip(b, vals):
                a2.text(rect.get_x() + rect.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        a2.set_xticks(range(len(groups)))
        a2.set_xticklabels([f"{g}\n{con[k]['vehicles']} vehicles" for g, k in zip(groups, con)], color=INK)
        a2.set_ylim(0, max(con[k]["median_cv_pixels"] for k in con) * 1.25)
        a2.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, labelcolor=INK)
        fig.tight_layout()
        fig.savefig(OUT / "speed.png", dpi=200)
        plt.close(fig)

    # 6) plates (step 22): read rate against character height
    p = ROOT / "reports/plates/metrics.json"
    if p.exists():
        m = json.loads(p.read_text(encoding="utf-8"))
        per = m["per_char_height"]
        hs = [int(k) for k in per]
        fig, ax = plt.subplots(figsize=(9, 4.6))
        style(ax, "Number plates: share read against letter height",
              "synthetic Pakistani-style plates, blur + JPEG; pretrained plate detector + OCR, no training")
        series = [("exact", "Read exactly"), ("auto_sent", "Challan sent without review"),
                  ("wrong_when_auto_sent", "Wrong among sent")]
        ends = []
        for si, (key, label) in enumerate(series):
            ys = [per[str(h)][key] if per[str(h)][key] is not None else float("nan") for h in hs]
            ax.plot(hs, ys, color=SERIES[si], linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=label)
            ends.append([ys[-1], hs[-1], label])
        ends.sort()
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.07)
        for y, x, label in ends:
            ax.annotate(label, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        need = m.get("min_char_height_for_90pct_exact")
        if need:
            ax.axvline(need, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
            ax.text(need + 0.4, 0.5, f"{need} px: 90 % read", color=INK2, fontsize=8.5)
        ax.set_xlabel("Height of the plate letters in the picture (px)", color=INK2)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(min(hs) - 1, max(hs) * 1.45)
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, labelcolor=INK)
        fig.tight_layout()
        fig.savefig(OUT / "plates.png", dpi=200)
        plt.close(fig)
    print(f"Saved charts to {OUT}")


if __name__ == "__main__":
    main()
