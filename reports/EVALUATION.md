# Evaluation: tracking, counting, violations, wrong way, speed and number plates

All numbers below come from `scripts/17_evaluate_tracking.py`, `scripts/18_evaluate_system.py`,
`scripts/20_evaluate_wrong_way.py`, `scripts/21_evaluate_speed.py`, `scripts/22_evaluate_plates.py` and
`scripts/19_make_charts.py`. The raw results are in `reports/tracking/`, `reports/system/`, `reports/wrong_way/`,
`reports/speed/` and `reports/plates/`. Settings were the
GUI defaults: `models/best.pt`, confidence 0.4, image size 960, run on an RTX 4070 Laptop GPU.

## 1. Ground truth without hand labelling

The UA-DETRAC annotation XMLs label every vehicle in every frame with a box, an **ID that stays the same for the
whole sequence**, and a type (car / van / bus / others). Each sequence also has a weather label (sunny / cloudy /
rainy / night) and "ignored regions" where nothing was labelled. That gives free ground truth for three tasks:

* **Tracking.** The predicted tracks are compared with the annotated IDs (MOTA, IDF1, ID switches;
  CLEAR-MOT / Ristani et al., IoU ≥ 0.5; `wld/mot.py`).
* **Counting.** The vehicles the system counts in the marked lanes are compared with the annotated vehicles in the
  same lanes.
* **Violations.** The *same lane rules* are run on the annotated boxes, IDs and types (`wld/detrac.py`). That gives
  exactly the violations a perfect detector and tracker would raise: a true violation is one vehicle of a class not
  allowed in a lane staying there for at least the grace period. Predicted alarms are then matched one-to-one to
  true violations: same video and lane, overlapping in time, ±1 s.

Boxes inside the ignored regions are dropped on both sides. UA-DETRAC labels no motorbikes, so Bike boxes are left
out of the scores. The system raised **0 Bike alarms** on these videos, so nothing was lost by doing this.

**Held-out data:** the **17 UA-DETRAC sequences the model never trained on** (the validation sequences: 15,041
frames, 10 minutes; 7 sunny, 4 cloudy, 3 rainy, 3 night). For the violation test, the 4 training-set sequences with
hand-marked lanes are added and reported separately as "seen". Lanes:
* 7 videos have lanes marked by hand in the GUI.
* 12 have automatic lanes: 11 held-out videos with lanes found by `16_auto_lanes.py` (not checked by hand), plus
  MVI_39501, whose saved GUI lanes were also found automatically.
* 2 sequences got no lanes (the lane finder failed), so they are used for tracking only.

Because the ground truth uses the same lanes, rough automatic lanes still give a fair test.

**Rule sets.** The saved rules give only 18 true violations in these short clips, too few to compare methods
reliably. So two stricter rule sets were added as stress tests. The ground truth follows whichever rules are used,
so all three are fair:

| Rule set | Meaning | True violations (19 videos, 12.5 min) |
|---|---|---|
| Saved rules | the lane rules saved in the GUI | 18 |
| HTV banned | HTV not allowed in any lane | 34 |
| Bus lane | kerb lane of each direction is bus / truck only (LTV not allowed) | 129 |

## 2. Violation detection: does tracking help?

![Violation F1](figures/violation_f1.png)

All 19 videos, each with the grace period the GUI suggests for it:

| Method | Saved rules F1 | HTV banned F1 | Bus lane F1 | Bus lane precision / recall |
|---|---|---|---|---|
| Annotated boxes, **no tracking** (tests the tracking-free logic alone) | 0.941 | 0.885 | 0.640 | 0.878 / 0.504 |
| YOLO, **no tracking** (system before this work) | 0.737 | 0.735 | 0.564 | 0.781 / 0.442 |
| YOLO + ByteTrack + class vote | 0.800 | 0.827 | 0.904 | 0.865 / 0.946 |
| YOLO + ByteTrack, no class vote | 0.750 | 0.811 | 0.907 | 0.871 / 0.946 |
| **YOLO + BoT-SORT + class vote** (recommended) | **0.800** | **0.827** | **0.912** | 0.867 / 0.961 |
| YOLO + OC-SORT + class vote | 0.800 | 0.827 | 0.912 | 0.867 / 0.961 |

The same comparison on held-out videos only (15 videos, 8.6 min):

| Method | Saved rules (16 true) | HTV banned (32 true) | Bus lane (79 true) |
|---|---|---|---|
| YOLO, no tracking | 0.743 | 0.738 | 0.608 |
| YOLO + BoT-SORT + class vote | 0.778 | 0.817 | 0.921 |

What the numbers show:

1. **The tracking-free design was the main weakness, not the detector.**
   * Even with *perfect* boxes, the per-lane timer reaches only F1 0.64 in dense traffic (bus lane).
   * It sees "a restricted vehicle is in the lane" but cannot tell vehicles apart. Two cars that follow each other
     become one event, so recall falls to 0.50.
   * Tracking keeps one timer per vehicle, which lifts recall to 0.96 and **F1 from 0.56 to 0.91**.
2. **Alarm timing.** Without tracking the mean alarm comes early: 0.3 s before the true violation with HTV banned,
   and 1.0 s before in the bus lane. The lane timer had
   already started on an earlier vehicle, so the alarm belongs to the wrong vehicle. With tracking the delay is
   about 0 s (−0.02 s).
3. **The class vote helps where classes flicker.** Under the saved rules it is the difference between 0.750 and
   0.800 F1. On one video an HTV was called LTV in a few frames, which reset its timer; the vote keeps it an HTV. In
   the bus lane, where cars are rarely misclassified, it changes nothing (0.904 vs 0.907).
4. **The trackers are close.**
   * BoT-SORT and OC-SORT are equal to or slightly better than ByteTrack in every test.
   * BoT-SORT is recommended because it has the fewest ID switches (section 3) at the same speed.

![Grace sweep](figures/grace_sweep.png)

**Grace-period sweep** (bus lane, the same grace for every video): with tracking, F1 stays between 0.80 and 0.94
for every grace period from 0.5 to 8 s. Without tracking it stays at 0.39–0.65.

### Where the remaining false alarms come from

All 6 false alarms under the saved rules were checked by hand (`reports/system/events.csv`):
* All 6 are **real buses** (UA-DETRAC type *bus*) that straddled two restricted lanes, in MVI_40701 (4) and
  MVI_40772 (2).
* The predicted box put the bus in the neighbouring lane for part of its stay. So the alarm was raised for the
  wrong lane, or once in each lane, and scored as a false alarm, while the right vehicle was flagged.

They are lane-boundary effects, not detection errors. A next step would be to raise **one alarm per vehicle per
continuous stay**, even when it moves between two restricted lanes. Tracking makes that possible.

### By weather (held-out videos, F1; true violations in brackets)

| Rules | Weather | No tracking | BoT-SORT |
|---|---|---|---|
| Bus lane | sunny (7 videos) | 0.508 (39) | 0.916 (39) |
| Bus lane | cloudy (3) | 0.308 (9) | 0.857 (9) |
| Bus lane | rainy (2) | 0.800 (26) | 0.962 (26) |
| Bus lane | night (3) | 0.750 (5) | 0.889 (5) |
| HTV banned | sunny / cloudy / rainy / night | 0.800 / 0.743 / 0.727 / 0.500 | 0.800 / 0.829 / 0.909 / 0.500 |

Night has only 1–5 true violations, so per-weather F1 is noisy. Use it as a trend only.

## 3. Tracking quality (17 held-out sequences, 15,041 frames)

![Tracking by weather](figures/tracking_by_weather.png)

| Tracker | MOTA | IDF1 | ID switches (per 100 vehicles) | Mostly tracked | Mostly lost | Time per frame |
|---|---|---|---|---|---|---|
| ByteTrack | 0.806 | 0.888 | 104 (12.4) | 93.7 % | 0.6 % | 0.76 ms |
| **BoT-SORT** | 0.802 | 0.888 | **65 (7.8)** | 93.7 % | 0.6 % | 0.75 ms |
| OC-SORT | 0.804 | 0.889 | 67 (8.0) | 93.7 % | 0.6 % | 1.10 ms |

BoT-SORT by weather:

| Weather | Sequences | MOTA | IDF1 | ID switches per 100 vehicles | Detection mAP@0.5 |
|---|---|---|---|---|---|
| sunny | 7 | 0.733 | 0.875 | 4.2 | 0.955 |
| cloudy | 4 | 0.837 | 0.885 | 13.3 | 0.928 |
| rainy | 3 | 0.772 | 0.870 | 9.9 | 0.896 |
| night | 3 | 0.944 | 0.969 | 3.0 | 0.977 |

* **Night is the easiest case** here: lit, well-separated cars on mostly empty roads.
* **Rain is the hardest for detection** (mAP 0.896, and 0.62 AP for HTV in MVI_63561) and gives the most ID
  switches.
* Sunny MOTA is pulled down by vehicles UA-DETRAC leaves unlabelled, such as parked and far-away cars (e.g.
  MVI_20062, MOTA 0.31). MOTA counts every one of them as a false positive.
* The tracker costs under 1.1 ms per frame. Detection runs at about 148 FPS on the RTX 4070 Laptop, so tracking
  does not slow the system down noticeably.

## 4. Counting

The system counts each tracked vehicle once, in the lane it used most. The annotated vehicles are counted the same
way, in the same lanes, on the 15 held-out sequences with lanes:

| Tracker | Counted / annotated (in lanes) | Total error | Per-lane error |
|---|---|---|---|
| ByteTrack | 694 / 604 | +14.9 % | 16.6 % |
| **BoT-SORT** | 677 / 604 | **+12.1 %** | 14.1 % |
| OC-SORT | 675 / 604 | +11.8 % | 14.4 % |

* On the **3 held-out videos with hand-marked lanes**, all 3 are counted exactly: MVI_20012 25/25, MVI_20034 16/16,
  MVI_63525 7/7.
* The largest error is MVI_39501 (automatic lanes for both directions): 48 counted vs 27 annotated. Its lanes include
  the opposite carriageway (G1, G2), where UA-DETRAC labelled no vehicles at all. On its near-side lanes C1–C4 the
  count is 31 vs 27.
* Counting over the *whole frame* gives +42 %. That mostly measures what UA-DETRAC leaves unlabelled (parked, far
  away, cut off at the edge), not tracker errors. Only 1–4 extra tracks per sequence come from one vehicle being
  split into two tracks
  (checked on three sequences).

## 5. Wrong-way detection

UA-DETRAC has no wrong-way drivers, so the same videos are used twice (`scripts/20_evaluate_wrong_way.py`):

* **Forward** (as filmed): every alarm is a false alarm, unless the annotations show a vehicle moving against its
  lane.
* **Reversed** (played backwards): every vehicle that drives along a lane now drives against it. The detector works
  frame by frame, so the cached detections are simply replayed in reverse order. The tracker and the wrong-way logic
  see a new video.

**Ground truth from the annotations:**
* A lane's legal direction = the direction most annotated vehicles drive through it in the forward clip.
* A true wrong-way vehicle = an annotated vehicle whose net movement through a lane is at least 1 box height
  against that direction.
* Alarms are matched to annotated vehicles by the vehicle's box at the moment of the alarm (IoU >= 0.3).

**Thresholds** were chosen on the 4 "seen" videos only and then fixed. The rule: the most conservative setting
(largest minimum travel, then largest minimum time) whose F1 is within 0.01 of the best, with no false alarm in the
forward clips. Result: at least **1.5 box heights** against the lane for at least **0.5 s** (speed measured over
1 s, at least 0.3 box heights per second).

![Wrong-way detection](figures/wrong_way.png)

Held-out videos (15 videos, 8.6 min; 555 vehicles drive against their lane when reversed):

| Setting | Precision (annotated vehicles only) | Recall | F1 | Median alarm delay | False alarms, forward clips |
|---|---|---|---|---|---|
| Annotated boxes and IDs (perfect tracker) | 1.000 (1.000) | 0.939 | 0.968 | 0.68 s | 1 |
| **YOLO + BoT-SORT (the system)** | **0.977 (0.994)** | **0.932** | **0.954** | 0.72 s | **1** |
| YOLO + ByteTrack / OC-SORT | 0.977 (0.994) | 0.932 | 0.954 | 0.72 s | 1 |
| Ablation: pixels instead of box heights (8 px/s, 25 px) | 0.941 (0.972) | 0.950 | 0.945 | 0.64 s | 5 |
| Ablation: end-to-end displacement, no jump check | 0.979 (0.994) | 0.933 | 0.956 | 0.72 s | 1 |

On the 4 seen videos (298 wrong-way vehicles) the system reaches F1 0.995 with no false alarm.

What the numbers show:

1. **It works almost as well as with perfect tracks.**
   * F1 is 0.954 with YOLO + BoT-SORT against 0.968 with the annotated boxes and IDs.
   * The alarm comes about 0.7 s after the vehicle starts moving the wrong way.
2. **The three trackers give the same result.**
   * The alarm fires within about a second of a vehicle appearing, before the trackers' ID handling differs.
3. **Measuring in box heights matters for false alarms.**
   * The pixel version fires 5 times on normal traffic, against once for box heights.
   * Far away a few pixels of box jitter look like real movement; in box heights they don't.
4. **The robust slope (Theil-Sen) and the jump check change almost nothing here** (0.956 vs 0.954). They are a
   safeguard for ID switches that these videos rarely show.
5. **Where the 12 wrong alarms on the reversed clips come from:**
   * 9 are real vehicles that UA-DETRAC leaves unannotated, such as MVI_39501's other carriageway. They do drive
     the wrong way in the reversed clip.
   * 3 are on annotated vehicles that do not move far enough against their lane to count.
6. **The single false alarm in normal traffic** (MVI_40701) is a vehicle drifting between the two carriageways of an
   undivided road.
7. **Threshold trade-off** (all held-out results are in `reports/wrong_way/sweep.csv`):
   * 2 box heights gives 0 false alarms, F1 0.944 and a 0.9 s delay.
   * 0.5 box heights gives 4 false alarms and F1 0.923.

**Lane direction:**
* Lanes without a set direction learn it from the first 5 vehicles that drive through them (80 % must agree). On the
  forward clips **52 of 76 lanes** learnt a direction within 15 s (median), all **52 correctly**. The other lanes had
  too little traffic in these short clips.
* The automatic lane finder had the right direction in **55 of 57 lanes**. The 2 wrong ones are in MVI_40701, an
  undivided road where vehicles of both directions use the same lanes.

**Limits:**
* A reversed vehicle shows its back where a real wrong-way driver shows its front. The method uses motion only, so
  this does not change what it measures, but a test on real footage is still needed.
* 8.6 minutes of normal traffic is short for measuring a false-alarm rate. One false alarm there is "about 7 per
  hour" with a wide uncertainty.

## 6. Speed estimation

The 4 corners of a lane are a rectangle on the road (lane width x the road length the lanes cover). They give a
homography from image pixels to metres. Speed is the Theil-Sen slope of the road position over 1 s.

UA-DETRAC has no speed ground truth and no road measurements, so two checks were made
(`scripts/21_evaluate_speed.py`):

![Speed checks](figures/speed.png)

* **Synthetic camera with known speeds.**
  * Setup: camera 8 m high, tilted 12 degrees down; 3 lanes from 14 m to 64 m; 30-120 km/h in both directions; box
    noise 0-2 px.
  * Lane homography: **0.3-0.4 % mean error**, at most 1.8 %.
  * One metres-per-pixel scale for the whole lane: 25-38 % error, because it sees a vehicle slow down to a third of
    its speed as it drives away.
  * This checks the geometry and the code, not a real camera.
* **Steadiness on UA-DETRAC.**
  * A vehicle's speed hardly changes in the 2-5 s it is in view. So the coefficient of variation (CV) of its 1-s
    speeds should be small.
  * The CV does not depend on the unknown road length, so no calibration is needed.
  * YOLO + BoT-SORT tracks (585 vehicles): median CV **0.13 with the homography against 0.55 for pixel speed**. 80 %
    of vehicles are steadier with the homography.
  * Annotated tracks give the same picture (0.14 vs 0.57).

**Limit:** real accuracy needs a measured road length and a reference, for example a car driven past the camera at a
known speed.

## 7. Number-plate reading

No plate model was trained. Two small pretrained ONNX models run on the CPU:
* a YOLOv9-tiny plate detector;
* a plate OCR for 0-9 and A-Z.

They read the 6 largest views of every offending vehicle, and the reads vote. There is no labelled Pakistani plate
footage, so `scripts/22_evaluate_plates.py` measures **how large a plate must be**:
* synthetic Pakistani-style plates (LEA-1234 style, some with a "PUNJAB" header);
* placed on a vehicle picture;
* scaled so the letters are 6-40 px tall;
* blurred and JPEG-compressed like a video frame;
* 120 plates per size.

![Plates](figures/plates.png)

| Letter height (px) | 6 | 8 | 10 | 12 | 16 | 20 | 28 | 40 |
|---|---|---|---|---|---|---|---|---|
| Plate found | 99 % | 100 % | 100 % | 100 % | 100 % | 99 % | 100 % | 100 % |
| Read exactly | 30 % | 84 % | 90 % | 92 % | 95 % | 89 % | 96 % | 92 % |
| Challan sent without review | 33 % | 82 % | 90 % | 92 % | 94 % | 90 % | 96 % | 92 % |
| Wrong plate among sent | 30 % | 7 % | 3 % | 1 % | 1 % | 1 % | 1 % | 1 % |

* **About 10 px tall letters** are needed for 90 % exact reads. Reading takes about 18 ms per vehicle view on the CPU.
* **Confidence of the least sure character**, not the average, decides whether a challan is sent without review:
  * Most wrong reads have only one wrong character, so their *average* confidence stays high.
  * On the plates with letters of 10 px and more, 7 % of reads above 0.7 average confidence were wrong, but only
    0.3 % above 0.7 minimum confidence.
* Remaining errors are mostly the thin synthetic "I" read as K / T / Y, and G read as O.

**Limits:**
* The UA-DETRAC test videos are 960x540 and filmed from far away. Their plates are a few pixels high, so those
  challans go to manual review.
* Real accuracy on Pakistani plates needs labelled local footage. For example, a phone with a 3x lens on a
  footbridge, 4K: letters of a plate 15-25 m away are well above 10 px.

## 8. Limits (state these in the report)

* **Small sample under the saved rules.** There are only 18 true violations. The stress-test rule sets exist for
  this reason, and they use the same videos and ground truth.
* **Automatic lanes.** 12 of the 15 held-out videos use automatic lanes, not checked by hand. They are fair for
  comparing methods, because the ground truth uses them too, but they are not a deployment-quality lane setup.
* **No Bike evaluation.** UA-DETRAC has no motorbike labels.
* **Seen vs held-out.** 4 of the 19 videos had frames in the training set and are reported separately. Every
  held-out sequence was also used to pick the best training epoch, though never trained on.
* **The UA-DETRAC class mapping decides "HTV".** car/van → LTV, bus/others → HTV. Minibuses labelled *van* count as
  LTV.
* **Wrong way, speed and plates** were tested without real wrong-way drivers, measured speeds or Pakistani plates
  (sections 5-7). Each has a check that is valid for what it measures, but local footage is the next step.

## 9. Reproduce

```bash
python scripts/15_images_to_video.py --src data/raw/UA-DETRAC/DETRAC-Images/DETRAC-Images/<sequence> --out data/raw/heldout_videos   # once per held-out sequence
python scripts/16_auto_lanes.py --source data/raw/heldout_videos --direction both --imgsz 960 --out-dir configs/eval_lanes
python scripts/17_evaluate_tracking.py      # ~3 min first time (detection is cached in reports/cache/), then ~1 min
python scripts/18_evaluate_system.py        # ~6 min
python scripts/20_evaluate_wrong_way.py     # ~7 min (uses the detections cached by step 18)
python scripts/21_evaluate_speed.py         # ~2 min
python scripts/22_evaluate_plates.py        # ~1 min (CPU)
python scripts/19_make_charts.py
```
