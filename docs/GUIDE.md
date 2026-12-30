# User guide: Traffic Violation Detection and E-Challan System

Everything in detail: setup, command line, evaluation, retraining and sharing. For a short tour see the [README](../README.md).

**Vehicle-type-based wrong-lane and overspeeding detection with number-plate OCR**

A computer-vision system that detects **traffic violations** (vehicles in lanes they may not use, overspeeding and wrong-way driving), **reads the number plate with OCR** and **generates an e-challan** for each offence. It flags **Bikes and heavy vehicles (HTV) that stay in lanes they may not use**. A
fine-tuned **YOLOv8** model detects and classifies every vehicle as **Bike / LTV / HTV**. You mark the lanes of a
camera view once (or let the program find them from the traffic), set **which vehicle classes may use each lane**,
and a **grace period** separates a short visit (overtaking) from a real violation.

| Vehicle class | Includes | Default rule for new lanes |
|---|---|---|
| **Bike** | motorcycles, scooters | allowed in lanes 1-2 only |
| **LTV** | cars, jeeps, vans, pickups | allowed in every lane |
| **HTV** | buses, trucks, trailers, tankers | allowed in lanes 1-2 only |

Every lane's rule can be changed in the GUI (tick Bike / LTV / HTV per lane). In the result video: **green** =
allowed, **yellow** = a not-allowed vehicle inside the grace period, **red** = violation (alarm + snapshot + CSV row).

**Optional vehicle tracking** (sidebar *Vehicle tracking*, or `--tracker botsort`): every vehicle keeps an ID, a
violation is one vehicle's stay (with its ID), the class is voted over all of the vehicle's frames, and vehicles are
counted per lane and class. It is off by default (the original per-lane timers). The full evaluation, with ground truth
taken automatically from the UA-DETRAC annotations, is in [reports/EVALUATION.md](../reports/EVALUATION.md).

**Optional smart features** (each a switch in the GUI sidebar, all off by default; they switch tracking on):

| Feature | What it does | Evaluated |
|---|---|---|
| **↩️ Wrong-way detection** | a vehicle moving against its lane's direction of travel (set per lane, or learnt from the traffic) | clips played backwards: recall 0.93, F1 0.95, 1 false alarm in 8.6 min of normal traffic (15 held-out videos) |
| **⏱️ Speed estimation** | km/h for every vehicle from the lane geometry (lane width + road length, measured once) + speeding alarms | synthetic camera: < 0.5 % error; steadier than pixel speed on 80 % of vehicles |
| **🔢 Number-plate reading** | reads the plate of every vehicle that broke a rule (pretrained ONNX models, CPU, no training) | synthetic plates: 90 % read exactly from 10 px tall letters |
| **🧾 E-challan + SMS** | one challan per offence of one vehicle in a local SQLite database, printable challan page, SMS to the owner | - |

The GUI has extra pages for these: **📊 Dashboard** (charts, and a **⚙️ Rules, speed limits & fines** tab where you
set yourself which vehicles may use each lane, each lane's speed limit and the challan amount of every violation),
**🧾 E-challans** (with manual review of unread plates),
**📝 Register vehicle** (link any plate to any phone number; real SMS through a free Android SMS-gateway app or Twilio),
**📱 SMS inbox** and **📈 Evaluation**. With every switch off the system gives exactly the same results as before.

> **Quick start** (works on Windows and Ubuntu):
>
> ```
> git clone https://github.com/hassan620/Traffic-Violation-Detection-and-E-Challan-System.git
> ```
>
> | | once | every time |
> |---|---|---|
> | **Windows** | double-click **`setup_env.bat`** | double-click **`run_gui.bat`** |
> | **Ubuntu** | open a terminal in the folder: **`bash setup_env.sh`** | **`bash run_gui.sh`** |
>
> The setup downloads about 3 GB. Details: [Windows](#2-setup-on-windows), [Ubuntu](#5-setup-and-run-on-linux) and [GUI_README.md](../GUI_README.md).

---

## Contents

1. [Where is what (paths)](#1-where-is-what-paths)
2. [Setup on Windows](#2-setup-on-windows)
3. [Run the GUI](#3-run-the-gui)
4. [Inference from the command line](#4-inference-from-the-command-line)
5. [Setup and run on Linux](#5-setup-and-run-on-linux)
6. [Results on the test videos](#6-results-on-the-test-videos)
7. [How the code works](#7-how-the-code-works)
8. [Retraining the model (optional)](#8-retraining-the-model-optional)
9. [Troubleshooting](#9-troubleshooting)
10. [Useful links](#10-useful-links)
11. [Bus stops (exempt zones)](#11-bus-stops-exempt-zones)
12. [Validation vs test: retrain?](#12-validation-vs-test-do-you-have-to-retrain)
13. [Git and GitHub](#13-git-and-github)
14. [Share it on the web (free)](#14-share-it-on-the-web-free)
15. [Documents](#15-documents)

---

## 1. Where is what (paths)

All paths are relative to the project folder.

### Model files

| File | What it is |
|---|---|
| **`models/best.pt`** | **the trained model** used by default everywhere: YOLOv8s fine-tuned on UA-DETRAC + MIO-TCD, classes Bike / LTV / HTV (mAP@0.5 = 0.94 on validation) |
| `models/best_stage1.pt` | the same model after training stage 1 (kept for comparison) |
| `models/train_summary.json` | training settings, hardware (RTX 5060, Windows) and final metrics |
| `yolov8s.pt` | COCO-pretrained YOLOv8s, the **baseline** for comparison (car→LTV, bus/truck→HTV, motorcycle→Bike) |
| `runs/wld_*_stage1/` | training curves, PR curves, confusion matrix (no weights) |
| `reports/detector/` | detector evaluation: fine-tuned vs COCO baseline (`comparison.md`, `metrics.json`, confusion matrices) |

### Inference code

| File | What it does |
|---|---|
| **`lane_gui.py`** | **the GUI** (entry point: sidebar settings + page bar; server settings in `.streamlit/config.toml`) |
| `gui/detect.py` | GUI page *Detect*: upload a video → mark lanes, rules, directions, speed calibration → detect |
| `gui/dashboard.py`, `gui/challans.py`, `gui/register.py`, `gui/inbox.py`, `gui/evaluation.py`, `gui/common.py` | the other GUI pages and their shared look |
| `run_gui.bat` / `run_gui.sh` | start the GUI on Windows / Linux |
| **`scripts/11_detect_violations.py`** | **command-line inference** on a video, a folder of videos or a webcam |
| `scripts/16_auto_lanes.py` | automatic lanes from the traffic, command line |
| `scripts/10_draw_lanes.py` | draw lane polygons in an OpenCV window, command line |
| `wld/detector.py` | loads the model (`VehicleDetector`) and returns Bike / LTV / HTV boxes |
| `wld/engine.py` | the video loop `run_video()`: detect → lane → rule → timer → video / CSV / snapshots |
| `wld/lanes.py` | lane polygons + rules (JSON) and `lane_for_box()`: which lane a vehicle is in (largest share of the box) |
| `wld/rules.py` | the grace-period timers: per lane (`LaneDwellMonitor`, default) and per vehicle (`TrackDwellMonitor`, tracking on) |
| `wld/tracking.py` | vehicle tracking (`VehicleTracker`: BoT-SORT / ByteTrack / OC-SORT from Ultralytics, class vote, counting) |
| `wld/autolanes.py` | automatic lane detection from vehicle paths |
| `wld/wrongway.py` | wrong-way detection (`WrongWayMonitor`: lane direction, robust speed along the lane, direction learning) |
| `wld/speed.py` | speed estimation (`SpeedMonitor`: lane homography, Theil-Sen speed, speeding alarms) |
| `wld/plates.py` | number-plate reading (`PlateReader`, `PlateCollector`: plate detector + OCR, vote over several views) |
| `wld/offences.py`, `wld/challan.py`, `wld/sms.py` | offences → plate → e-challan database, printable challan, SMS inbox / real SMS gateway |
| `models/plates/` | the two pretrained plate models (ONNX, 11 MB): plate detector and plate OCR |

### Evaluation code (tracking, counting, violations)

| File | What it does |
|---|---|
| `scripts/17_evaluate_tracking.py` | tracking (MOTA, IDF1, ID switches), counting and detection accuracy on the 17 held-out UA-DETRAC sequences |
| `scripts/18_evaluate_system.py` | violation detection: automatic ground truth from the annotations, with / without tracking, 3 rule sets, grace sweep |
| `scripts/19_make_charts.py` | charts for the report (`reports/figures/`) |
| `scripts/20_evaluate_wrong_way.py` | wrong-way detection: clips forward (false alarms) and reversed (recall), thresholds chosen on the seen videos, ablations |
| `scripts/21_evaluate_speed.py` | speed: synthetic camera with known speeds + steadiness of each vehicle's speed on UA-DETRAC |
| `scripts/22_evaluate_plates.py` | plate reading against letter size on synthetic Pakistani-style plates |
| `scripts/23_export_onnx.py` | makes `models/best.onnx` (light web version) and checks that it finds the same vehicles as `best.pt` |
| `wld/detrac.py` | reads UA-DETRAC annotation XMLs (boxes, vehicle ids, types, weather, ignored regions) |
| `wld/mot.py` | CLEAR-MOT and IDF1 tracking metrics |
| `wld/evaluation.py` | detection cache and event scoring shared by steps 17 and 18 |
| `reports/EVALUATION.md` | **the results** (tables + charts); raw numbers in `reports/system/`, `reports/tracking/`, `reports/wrong_way/`, `reports/speed/`, `reports/plates/` |

### Lanes, videos and results

| Path | Contents |
|---|---|
| `configs/auto/<video>.json` | the **saved lanes and rules** of each test video (+ `_preview.jpg`, `_background.jpg`); the GUI loads them by file name |
| `data/raw/test_videos/*.mp4` | 8 UA-DETRAC test videos (25 fps, 960×540) |
| `outputs_gui/<video>/` | GUI results: `annotated_h264.mp4` (plays in the browser), `annotated.mp4`, `violations.csv`, `snapshots/`, `summary.json` |
| `outputs/<video>/` | the same, from `scripts/11_detect_violations.py` |
| `data/raw/heldout_videos/*.mp4` | the other 13 held-out UA-DETRAC sequences as videos (evaluation only; made with step 15) |
| `configs/eval_lanes/<video>.json` | automatic lanes of those 13 videos (evaluation only, not checked by hand) |
| `data/echallan.db` | e-challan database (owners, fines, challans, SMS); made on first use, reset on the E-challans page |
| `data/samples/*.mp4` | 4 of the test videos, offered as sample videos in the GUI (these go to GitHub) |
| `configs/auto/MVI_20012_busstop.json` | example with a bus-stop zone (section 11) |
| `web/`, `run_ngrok.bat` / `run_ngrok.sh`, `.gitignore` | sharing: online version, public link, Git (sections 13-14) |
| `docs/` | one-page IEEE paper and project report (section 15) |
| `configs/fines.json` | fine amounts per offence and vehicle class (demo values, edit freely) |
| `configs/sms.json` | SMS gateway login, written by the GUI (private: do not share) |
| `data/ground_truth_auto.csv` | every restricted stay in the 8 test videos under the saved rules, from the annotations (format of `templates/ground_truth_template.csv`) |

### Folder tree

```
wrong_lane_detection/
├── README.md                 this file
├── GUI_README.md             GUI manual: lane marking, rules, automatic lanes, area rule
├── setup_env.sh              Ubuntu / Linux: one-time setup (conda, or .venv without conda)
├── setup_env.bat             Windows: one-time setup with conda (environment "Lane_voilation")
├── setup_venv.bat            Windows: one-time setup without conda (.venv)
├── run_gui.bat / run_gui.sh  start the GUI (Windows / Linux)
├── environment.yml           conda environment (tested package versions)
├── requirements.txt          pip packages (tested versions)
├── lane_gui.py               the GUI (entry point)
├── gui/                      the GUI pages (Detect, Dashboard, E-challans, Register vehicle, SMS inbox, Evaluation)
├── .streamlit/config.toml    GUI server settings (port 8501, upload limit 4 GB, theme)
├── models/                   best.pt, best_stage1.pt, train_summary.json, plates/ (plate detector + OCR)
├── yolov8s.pt                COCO baseline model
├── wld/                      the library used by the GUI and every script
├── scripts/                  00-23, run with python scripts/<name>.py (--help lists the options)
├── configs/                  lane configs: auto/<video>.json (GUI), lanes_example.json
├── data/raw/test_videos/     test videos
├── data/dataset/, data/interim/*/groups.csv   training split lists (images not included)
├── reports/, runs/           detector evaluation and training curves
├── templates/                ground-truth template for evaluating alarms
├── tests/test_pipeline.py    self-test (no data or model needed)
├── outputs/, outputs_gui/    results are written here
```

The training images (UA-DETRAC, MIO-TCD, about 15 GB) are **not** in this package; they are only needed to retrain
(section 8).

---

## 2. Setup on Windows

**You need:** Windows 10/11 (64-bit), about 8 GB free disk space, an internet connection for the first setup. An
NVIDIA GPU with a recent driver is recommended (the model was trained on an RTX 5060); without one everything still
works on the CPU, only slower.

1. **Clone or download** the project to a short folder **without spaces or non-English characters**, for example
   `D:\wrong_lane_detection` (OpenCV cannot read paths with non-English characters on Windows).
2. **Install the Python environment once** - choose one:
   - **A. With conda (recommended).** Install [Miniconda](https://www.anaconda.com/download/success) (64-bit,
     "Just me", default options). Then double-click **`setup_env.bat`**. It creates the conda environment
     **`Lane_voilation`** from `environment.yml` (about 3 GB download, 5-15 minutes) and runs the self-test.
   - **B. Without conda.** Install [Python 3.11-3.13](https://www.python.org/downloads/) (tick *"Add python.exe to
     PATH"*). Then double-click **`setup_venv.bat`**. It creates a `.venv` folder and installs the same packages.
3. The setup window should end with **`All self-tests passed.`** and a package list with `OK` lines. If the
   *Hardware* part shows `Device: cpu` although you have an NVIDIA GPU, update the NVIDIA driver (CUDA 12.8 needs
   driver 570 or newer) and run the setup again.

<details>
<summary>The same setup by hand (Anaconda Prompt / Command Prompt)</summary>

```bat
cd /d D:\wrong_lane_detection
:: A. conda
conda env create -f environment.yml
conda activate Lane_voilation
:: B. or a plain virtual environment
py -3 -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
:: check
python tests\test_pipeline.py
python scripts\00_check_setup.py
```
No NVIDIA GPU: use `https://download.pytorch.org/whl/cpu` instead of `.../cu128` (in `environment.yml` replace
`cu128` with `cpu`).
</details>

ffmpeg does **not** have to be installed: the `imageio-ffmpeg` package brings its own copy, which converts the
result videos so they play in the browser.

---

## 3. Run the GUI

Double-click **`run_gui.bat`**. A command window opens (keep it open; closing it stops the GUI) and after a few
seconds your browser shows **http://localhost:8501**. By hand:
```bat
cd /d D:\wrong_lane_detection
conda activate Lane_voilation
python -m streamlit run lane_gui.py
```

The pages are in the bar at the top: **🚦 Detect**, **📊 Dashboard**, **🧾 E-challans**, **📝 Register vehicle**,
**📱 SMS inbox**, **📈 Evaluation**. *Detect* has three steps (full manual: [GUI_README.md](../GUI_README.md)):

1. **Upload a video** (up to 4 GB) or **pick a sample video** from the list.
2. **Mark the lanes and their rules.** *Manual lane marking* opens by itself: choose the number of lanes and click the
   **4 corners of each lane** (start with the kerb lane; bottom corners on the bottom edge, top corners as far up the
   road as the lane lines are visible), then **Use these lanes**. Or press **🤖 Automatic lane detection** (works on
   busy roads). In the **lane rules** table tick which classes may use each lane, rename lanes, or delete a wrong lane
   (🗑), then **💾 Save lane rules**. Lanes are saved per video in `configs\auto\<video>.json` and loaded again next
   time. The test videos already have saved lanes - press **Cancel** in the marking box to keep them. The table also
   sets each lane's **direction** (for wrong-way detection), and **📏 Speed calibration** takes the lane width and
   the road length the lanes cover (for speeds).
3. **Detect violations.** Set the grace period (a suggestion for the video is pre-filled) and press
   **▶ Detect violations**. You get the annotated video, the list of violations (CSV download), snapshots, and, if
   there are none, the *closest cases*.

**Sidebar:** detection confidence (default 0.4), traffic direction for automatic lanes (one way coming / going, or
both), show vehicles outside the lanes, **vehicle tracking** (Off by default; *BoT-SORT (recommended)*, ByteTrack or
OC-SORT: each box shows its vehicle ID `#12`, each violation names its vehicle, and the result shows the vehicles
counted per lane and class), the **smart features** (wrong-way detection, speed estimation + speed limit, number-plate
reading, e-challan + SMS; all off by default, they switch BoT-SORT tracking on), and under *Advanced* the model file
(`models/best.pt` or the `yolov8s.pt` baseline) and image size (default 960).

**Real SMS:** on *Register vehicle* add your car's plate with your phone number. To send real messages, install the
free Android app **SMS Gateway for Android** (sms-gate.app) on a phone with a SIM card, switch on its *Local Server*,
and enter the address, username and password it shows under *SMS gateway* (or use Twilio). A challan for a
registered plate then sends a real SMS; every other (made-up demo) owner only gets an inbox message.

**How a vehicle's lane is decided:** the lane that covers the **largest part of the lower half of its box**. A
vehicle that only touches the next lane stays in the lane holding most of it; less than half on marked lanes = no
lane (parked cars, pavement, other side of the road). Details: GUI_README.md, section 3.

---

## 4. Inference from the command line

In an *Anaconda Prompt* (conda) or a Command Prompt with `.venv\Scripts\activate`, inside the project folder:

```bat
conda activate Lane_voilation
cd /d D:\wrong_lane_detection

:: one video with its saved lanes and rules (same settings as the GUI)
python scripts\11_detect_violations.py --source data\raw\test_videos\MVI_40191.mp4 --lanes configs\auto\MVI_40191.json --weights models\best.pt --conf 0.4 --imgsz 960 --grace 3.2

:: show a live window while it runs (q stops), play a sound on each violation
python scripts\11_detect_violations.py --source data\raw\test_videos\MVI_40191.mp4 --lanes configs\auto\MVI_40191.json --conf 0.4 --imgsz 960 --show --alarm

:: with vehicle tracking: one violation per vehicle (with its ID) + vehicle counts per lane in summary.json
python scripts\11_detect_violations.py --source data\raw\test_videos\MVI_40191.mp4 --lanes configs\auto\MVI_40191.json --conf 0.4 --imgsz 960 --grace 3.2 --tracker botsort

:: every optional feature: wrong-way, speed (road length 40 m, limit 60 km/h), plates, e-challan + SMS
python scripts\11_detect_violations.py --source data\raw\test_videos\MVI_63525.mp4 --lanes configs\auto\MVI_63525.json --conf 0.4 --imgsz 960 --grace 3 --tracker botsort --wrong-way --road-length 40 --speed-limit 60 --challans

:: COCO baseline model for comparison
python scripts\11_detect_violations.py --source data\raw\test_videos\MVI_40191.mp4 --lanes configs\auto\MVI_40191.json --weights yolov8s.pt --conf 0.4 --imgsz 960

:: webcam / USB camera (lanes drawn for that camera first, see below)
python scripts\11_detect_violations.py --source 0 --lanes configs\lanes.json --show
```

Results go to `outputs\<video>\`: `annotated.mp4`, `violations.csv` (event, lane, class, start / alarm / end time,
duration, confidence, snapshot, vehicle ID when tracking), `snapshots\event_###_laneN.jpg`, `summary.json` (settings, FPS, violations per lane,
closest cases). With the optional features also `wrong_way.csv`, `speeds.csv`, `speeding.csv`, `offences.csv` (every
offence with its plate and challan number) and `challans\challan_EC-######.html` (printable).

| Option | Meaning | Default |
|---|---|---|
| `--weights` | model file | `models/best.pt` |
| `--lanes` | lane config (from the GUI: `configs/auto/<video>.json`) | `configs/lanes.json` |
| `--grace` | grace period in seconds | value in the lane config |
| `--conf` / `--imgsz` | detection confidence / image size (the GUI uses 0.4 / 960) | 0.5 / 640 |
| `--stride 2` | use every 2nd frame (faster, timing stays correct) | 1 |
| `--no-video` | don't write `annotated.mp4` | off |
| `--save-detections` | cache detections for `13_grace_ablation.py` | off |
| `--tracker` | `none`, `botsort` (best in the evaluation), `bytetrack`, `ocsort` | `none` |
| `--wrong-way` | wrong-way detection (lane directions from the lane config, else learnt from the traffic) | off |
| `--speed`, `--road-length M`, `--lane-width M` | speed estimation; road length of the marked lanes in metres (or saved calibration) | off, 3.5 m |
| `--speed-limit KMH` | speeding alarms above this speed (a lane's own limit, `speed_limit_kmh` in the lane config, wins) | off |
| `--plates` / `--challans` | read the plates of offenders / also issue e-challans + SMS (`data/echallan.db`) | off |

Lanes for a new camera without the GUI: `python scripts\10_draw_lanes.py --source <video> --out configs\lanes.json`
(click the corners of lane 1, press `n` for the next lane, `s` to save) or automatically with
`python scripts\16_auto_lanes.py --source <video>` (writes `configs\auto\<video>.json` - careful, this replaces
the lanes saved for that video).

---

## 5. Setup and run on Linux

Open a terminal in the project folder (Ubuntu: right-click → *Open in Terminal*):
```bash
bash setup_env.sh                            # once: makes the environment, ends with "All self-tests passed."
bash run_gui.sh                              # GUI at http://localhost:8501, Ctrl+C stops it
```
`setup_env.sh` uses Miniconda / Anaconda when it is installed (environment `Lane_voilation`), otherwise a plain Python
environment in `.venv`, which needs Python 3.11 - 3.13 and `sudo apt install python3-venv` (Ubuntu 24.04 has 3.12;
on Ubuntu 22.04, which has 3.10, install Miniconda). Environments cannot be copied between Windows and Ubuntu: run the
setup once on each computer.

Command line, with the environment active (`conda activate Lane_voilation` or `source .venv/bin/activate`):
```bash
python scripts/11_detect_violations.py --source data/raw/test_videos/MVI_40191.mp4 --lanes configs/auto/MVI_40191.json --conf 0.4 --imgsz 960
```

---

## 6. Results on the test videos

Checked on the final package (RTX 4070 Laptop, `models/best.pt`, confidence 0.4, image size 960) with the lanes and
rules saved in `configs/auto/` and each video's suggested grace period:

| Video | Lanes (as saved) | Grace | Violations | Speed |
|---|---|---|---|---|
| MVI_20011 | 3, hand-marked: L1 all, L2/L3 LTV only | 1.1 s | 0 (closest: HTV 0.9 s in L2) | 123 FPS |
| MVI_20012 | 3, hand-marked: L1 all, L2 Bike+LTV, L3 LTV only | 2.0 s | 0 | 133 FPS |
| MVI_20032 | 3, hand-marked: L1/L2 LTV only, L3 all | 0.7 s | 0 (only cars) | 111 FPS |
| MVI_20034 | 3, hand-marked: L1 all, L2/L3 LTV only | 3.0 s | 0 (closest: HTV 0.4 s in L2) | 128 FPS |
| MVI_39501 | automatic, low confidence | 1.9 s | 1 (HTV in C4) - better mark by hand | 120 FPS |
| MVI_40191 | automatic, high confidence, one way L1-L4 | 3.2 s | 1 (truck in L3, 14.6-22.1 s) | 154 FPS |
| MVI_40241 | 4, hand-marked: L1 all, L2-L4 LTV only | 1.8 s | 0 (closest: HTV 1.8 s in L3) | 160 FPS |
| MVI_63525 | 3, hand-marked: L1/L2 LTV only, L3 all | 3.0 s | 1 (bus at the bus stop in L1, set to LTV only) | 158 FPS |

Detector (validation set, `models/train_summary.json`): precision 0.94, recall 0.90, mAP@0.5 0.94,
mAP@0.5:0.95 0.71. MVI_20012, 20034, 39501 and 63525 were never trained on; MVI_20011, 20032, 40191 and 40241 had some
frames in the training set (mention this in the report). The grace period is short here because a camera sees only
a few seconds of road; the GUI suggests 40 % of the typical time a vehicle stays in one lane area (10 s fits long
views of slow traffic).

---

## 7. How the code works

```
run_video(source, layout, out_root, detector, grace, ...)          wld/engine.py
│  opens the video, reads fps/size, scales the lane polygons, opens writers
├─ for every frame (or every Nth with --stride):
│   ├─ detector(frame)                    wld/detector.py  VehicleDetector.__call__
│   │     YOLO predict -> [Detection(x1, y1, x2, y2, cls in {Bike, LTV, HTV}, conf)]
│   │     (a COCO model is mapped: motorcycle->Bike, car->LTV, bus/truck->HTV)
│   ├─ classify_detections(dets, layout)  wld/engine.py
│   │     lane    = LaneLayout.lane_for_box(box): lane covering the largest share of the box's
│   │               lower half (integral images of the lane masks); no lane if < 50 % on lanes
│   │     allowed = class ticked for that lane   -> restricted = {lane: [(cls, conf)]}
│   ├─ monitor.update(t, frame, restricted)   wld/rules.py  LaneDwellMonitor
│   │     per lane: timer runs while a not-allowed vehicle is in the lane (short detection gaps
│   │     tolerated); state clear / grace / violation; dwell >= grace -> ViolationEvent
│   ├─ draw_frame(...)                     lanes, coloured boxes, timers
│   ├─ new event   -> snapshot jpg (+ alarm sound with --alarm)
│   └─ closed event -> row in violations.csv
└─ end: close open events, write summary.json (FPS, counts per lane, closest cases)
```

**With tracking** (`tracker="botsort"` etc., `wld/tracking.py`): the detector runs at confidence 0.1, the tracker
starts and first matches tracks only from boxes >= the chosen confidence (0.4) and uses the weaker boxes to keep
partly hidden vehicles (ByteTrack idea). Each track's class is the class with the highest summed confidence over its
frames. `TrackDwellMonitor` keeps one timer per (vehicle, lane), so two not-allowed vehicles following each other are
two violations - without tracking they count as one event (the per-lane timer cannot tell them apart; the evaluation
shows this is the main source of missed violations in dense traffic).

**Smart features** (all need tracking, all in the same frame loop):
* **Wrong way** (`wld/wrongway.py`): each lane has a direction (coming toward / going away from the camera) from the
  lane config, or learnt from the first 5 vehicles that drive through it (80 % must agree). Every vehicle's road
  point (bottom-centre of its box) is projected on the lane's long axis; its speed along the lane is the Theil-Sen
  slope over the last second, in **box heights per second** (so one threshold works near and far). Moving against
  the lane for >= 0.5 s and >= 1.5 box heights = wrong way (thresholds chosen on the seen videos).
* **Speed** (`wld/speed.py`): the 4 corners of each lane are a rectangle on the road (lane width x road length), so
  they give a homography from the image to metres; speed = Theil-Sen slope of the road position over 1 s.
* **Plates and challans** (`wld/plates.py`, `wld/offences.py`, `wld/challan.py`, `wld/sms.py`): the 6 largest views
  of each vehicle are kept; when it has an offence and has left the picture, the plate detector + OCR read every
  view and vote (confidence = weakest character); one challan per vehicle and offence type; plate not read
  confidently -> *manual review*.

`replay_detections()` re-runs only the rules on cached detections (used by the
grace-period ablation). Automatic lanes (`wld/autolanes.py`) follow vehicles for a few frames, find the road's
vanishing point, project every vehicle onto the bottom row and cluster the positions into lanes - see GUI_README.md,
section 4.

---

## 8. Retraining the model (optional)

Only needed to train again (for example with your own videos). The scripts are numbered in the order to run them;
every script lists its options with `--help`.

| # | Command | Produces |
|---|---|---|
| 0 | `python tests\test_pipeline.py`, `python scripts\00_check_setup.py` | self-test, hardware + recommended settings |
| 1 | `python scripts\01_inspect_dataset.py data\raw\UA-DETRAC` | what is inside a download |
| 2 | `python scripts\02_prepare_uadetrac.py --src data\raw\UA-DETRAC --every 10 --max-images 6000` | `data\interim\uadetrac\` |
| 3 | `python scripts\03_prepare_miotcd.py --src data\raw\MIO-TCD-Localization --max-images 8000` | `data\interim\miotcd\` |
| 4 | `python scripts\04_extract_frames.py --videos data\raw\own_videos --every-sec 1.0` | frames of your videos |
| 5 | `python scripts\05_prelabel_frames.py --frames data\raw\own_frames --weights yolov8x.pt` | pre-labels to correct in Roboflow |
| 6 | `python scripts\06_prepare_own_labels.py --src data\raw\roboflow_export` | `data\interim\own\` |
| 7 | `python scripts\07_build_dataset.py` | `data\dataset\` (leak-free split by video) |
| 8 | `python scripts\08_train.py --dry-run`, then `python scripts\08_train.py` | `models\best.pt` |
| 9 | `python scripts\09_evaluate_detector.py --weights models\best.pt --baseline yolov8s.pt --official` | `reports\detector\` |
| 12 | `python scripts\12_evaluate_violations.py --gt data\ground_truth.csv` | alarm precision / recall / F1 |
| 13 | `python scripts\13_grace_ablation.py --videos data\raw\test_videos --gt data\ground_truth.csv` | grace period 0/5/10/15 s |
| 14 | `python scripts\14_lane_accuracy.py sample --source <video> --lanes <lanes.json> --n 200`, then `score` | lane-assignment accuracy |
| 15 | `python scripts\15_images_to_video.py --src data\raw\UA-DETRAC\DETRAC-Images\DETRAC-Images\MVI_40701` | test video from an image sequence (25 fps) |

**Datasets** (put them under `data\raw\` and extract every archive there):
- **UA-DETRAC** ([project page](https://sites.google.com/view/daweidu/projects/ua-detrac)):
  [images](https://drive.google.com/file/d/1fQC6CEWOeL9pnJ4ZdD7U2gromcnWDRgm/view?usp=sharing),
  [XML annotations](https://drive.google.com/drive/folders/1am_x3ywLJnABq4REtzbi0XTu5csFrp8v?usp=sharing)
  (or the [Zenodo copy](https://zenodo.org/records/14030107)). 25 fps, so step 2 keeps every 10th frame; ignored
  regions are painted grey; it has no motorcycles.
- **MIO-TCD Localization** ([dataset page](https://tcd.miovision.com/challenge/dataset.html)):
  [MIO-TCD-Localization.tar](https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar) (images +
  `gt_train.csv`, extract with 7-Zip on Windows). Gives Bike and HTV examples.
- **Your own videos** (optional, best results): footbridge/overpass, tripod, 1080p 30 fps, all lanes visible, in
  `data\raw\own_videos\`; label in [Roboflow](https://app.roboflow.com) (classes Bike, LTV, HTV; export *YOLOv8*,
  no resize).

**Training** (`08_train.py`) reads the GPU/VRAM and picks the model and batch size (8 GB → YOLOv8s, batch 16).
Stage 1 trains on all data from COCO weights; stage 2 fine-tunes on your own frames with a frozen backbone (skipped
when there are none). Results: `models\best.pt`, `models\best_stage1.pt`, `models\train_summary.json`, `runs\`.
Interrupted: `python scripts\08_train.py --resume runs\<name>_stage1\weights\last.pt`. No GPU: train on
[Google Colab](https://colab.research.google.com) (upload the folder with `data\interim` and `data\dataset`,
`pip install -r requirements.txt`, `python scripts/08_train.py`).

**Ground truth for steps 12-13:** copy `templates\ground_truth_template.csv` to `data\ground_truth.csv` and write one
row per Bike/HTV that enters a not-allowed lane (lane, enter/leave time in seconds, class).

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `setup_env.bat`: *Miniconda / Anaconda was not found* | install Miniconda (section 2), or use `setup_venv.bat` |
| `run_gui.bat`: *The Python environment was not found* | run `setup_env.bat` (or `setup_venv.bat`) first |
| Browser doesn't open | open http://localhost:8501 yourself; keep the black window open |
| Windows Firewall asks about Python | *Allow* on private networks (or cancel - the GUI still works on this PC) |
| `Port 8501 is already in use` | another GUI window is still open: close it, or `python -m streamlit run lane_gui.py --server.port 8502` |
| `00_check_setup` shows `Device: cpu` with an NVIDIA GPU | update the NVIDIA driver (570+), run the setup again |
| `CUDA out of memory` while training | lower `--batch` (e.g. 8) or `--imgsz 640` |
| Result video doesn't play in the browser | `pip install imageio-ffmpeg` (part of the setup), or open `annotated.mp4` in [VLC](https://www.videolan.org/vlc/) |
| *... is open in another program* | close the result video / CSV in other programs, run again |
| Images or videos can't be read | the folder path has non-English characters: move the project to e.g. `D:\wrong_lane_detection` |
| 0 violations although an HTV drives in an LTV-only lane | see *Closest cases* in the GUI: mark the lanes further up the road or lower the grace period |
| Lanes in the wrong place / extra lanes | GUI: ✏️ Manual lane marking, or 🗑 delete wrong lanes in the rules table |
| Lane window of `10_draw_lanes.py` doesn't open | the PC has no display: use the GUI instead |
| *Number-plate reading is not available* | run `setup_env.bat` again, or `pip install --no-deps -r requirements-plates.txt` in the environment |
| *Speed estimation is on, but this camera has no speed calibration* | step 2 → 📏 Speed calibration: enter the road length the lanes cover, Save |
| Every challan says *manual review* | the plates are too small to read (letters need about 10 px): film closer / with zoom, or type the plate on the E-challans page |
| Real SMS: *could not reach the SMS service* | phone and PC on the same Wi-Fi? SMS Gateway app open with *Local Server* started? URL `http://<phone-ip>:8080/message`, username and password as shown in the app |
| Real SMS not sent although a challan was issued | only vehicles registered on *Register vehicle* get a real SMS; check the plate there matches the plate read (letters and digits only) |
| Wrong-way alarms on normal traffic | check each lane's **direction** in the lane table (traffic toward / away from the camera), or set *learn from traffic* |
| Yellow note *The GPU is out of memory ... runs on the CPU* | another program holds the GPU memory (e.g. a local AI model server such as Ollama): close it and restart the GUI; until then detection runs on the CPU (about 12 FPS) |

---

## 10. Useful links

**Datasets:** [UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac) ·
[MIO-TCD](https://tcd.miovision.com/challenge/dataset.html) · [COCO](https://cocodataset.org) (pretrained weights)

**Tools:** [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) ([train](https://docs.ultralytics.com/modes/train/),
[predict](https://docs.ultralytics.com/modes/predict/), [GitHub](https://github.com/ultralytics/ultralytics)) ·
[PyTorch install selector](https://pytorch.org/get-started/locally/) ·
[Miniconda](https://www.anaconda.com/download/success) · [Python](https://www.python.org/downloads/) ·
[Streamlit](https://docs.streamlit.io) · [OpenCV](https://docs.opencv.org/4.x/) · [Roboflow](https://roboflow.com) ·
[CVAT](https://www.cvat.ai) · [Google Colab](https://colab.research.google.com) · [VLC](https://www.videolan.org/vlc/)

**Papers to cite**
1. J. Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection," CVPR 2016. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)
2. G. Jocher, A. Chaurasia, J. Qiu, "Ultralytics YOLOv8," 2023. [GitHub](https://github.com/ultralytics/ultralytics)
3. T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312)
4. L. Wen et al., "UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking," CVIU 2020. [arXiv:1511.04136](https://arxiv.org/abs/1511.04136)
5. Z. Luo et al., "MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization," IEEE TIP 2018.

**Licences:** MIO-TCD is CC BY-NC-SA 4.0 (non-commercial); check UA-DETRAC's terms on its project page. Both are fine
for coursework.

---

## 11. Bus stops (exempt zones)

Problem: in `MVI_20012.mp4` two buses (routes 79 and 319) stop at a bus stop in lane 1. The model sees an HTV in lane 1 for 0.2-18.6 s and 20.8-37.4 s. If lane 1 is allowed for all, nothing happens. If lane 1 is LTV only, both buses are flagged.

Two ways to handle it:

1. **Keep the stopping lane open to HTV** (the proposal rule: lanes 1-2 open to all). Simplest.
2. **Add an exempt zone** to the lane JSON. A detection is exempt when the bottom-centre of its box is inside a zone that lists its class:

```json
"exempt_zones": [
  {"name": "bus stop", "polygon": [[300,60],[530,60],[530,540],[300,540]], "allowed": ["HTV"]}
]
```
Other classes are still checked inside the zone. Zones are drawn as blue outlines. Example: `configs/auto/MVI_20012_busstop.json` (lane 1 = Bike+LTV, grace 3 s). With the zone: 0 events; without: 2 events (replay of cached detections).

Zones also work with vehicle tracking, and they are kept when you save rules or mark new lanes in the GUI. They are added in the JSON file only.

Run it (cmd):
```
python scripts/11_detect_violations.py --source data/raw/test_videos/MVI_20012.mp4 --lanes configs/auto/MVI_20012_busstop.json --save-detections
```

**"2 violations but only 1 detected" on MVI_20012.** First bus stays 18.4 s, second 16.6 s. With lane 1 restricted we measured: grace 3, 10 and 15 s -> 2 events; grace 20 s -> 0. A grace between 16.6 and 18.4 s flags only the first bus. Another cause is merging: without vehicle tracking, two restricted vehicles one after another in the same lane without a gap form one event (switch tracking on to count them separately). Check `outputs/<video>/summary.json` (`longest_restricted_stay`) and `violations.csv` to see which case you had.

## 12. Validation vs test (do you have to retrain?)

What happened: training used a train and a validation split only. `data.yaml` points "test" at the validation list when the test list is empty, so `09_evaluate_detector.py` scored the validation images. The split was 90/10 **by sequence**: 83 UA-DETRAC sequences for training and 17 others for validation, none in both (`data/dataset/train.txt`, `val.txt`).

What changed: `07_build_dataset.py` now makes a separate test part too: **80/10/10 by sequence** (`--public-split group`, default; `--public-test 0` gives the old 90/10 split). `--public-split image` is a random image split, for comparison only. Your own data keeps the proposal's 70/20/10 split by video.

**Do you have to redo training?**
* **Not for the results in [reports/EVALUATION.md](../reports/EVALUATION.md).** Its 17 held-out sequences were never trained on. They did help to pick the best epoch, so call the detector numbers **validation** scores.
* For a strict test score on data used for nothing else: yes, about 2.5 hours on the RTX 5060 (first run: 2.4 h, 82 epochs).
* Best test: your own footage, split by video, as in the proposal.

**Keep the current lists first:** `data/dataset/train.txt` and `val.txt` record what `models/best.pt` was trained on, and steps 17-20 use them to tell seen from held-out videos. Copy the folder (`xcopy data\dataset data\dataset_v1 /E /I`) before you build a new split.

Redo it (cmd, `.venv` active):
```
python scripts/07_build_dataset.py
python scripts/08_train.py --model yolov8s.pt --batch 16 --workers 4 --device 0 --imgsz 640
python scripts/09_evaluate_detector.py --split test --official
```
This overwrites `models/best.pt`: copy the old one first (`copy models\best.pt models\best_old.pt`). The test split is used once, after training. Then update the numbers in the slides, paper and README.

## 13. Git and GitHub

The repository contains code, `models/best.pt` (22 MB), `models/plates` (11 MB), `models/best.onnx` (45 MB), lane configs, four sample videos (`data/samples`), reports and docs. It does **not** contain datasets, `data/raw/*` (your videos), training outputs, `yolov8s.pt` (downloaded automatically) or `.venv` (see `.gitignore`). `configs/sms.json` (SMS login) and `data/echallan.db` (registered phone numbers) are left out too - never add them.

Get the project:
```
git clone https://github.com/hassan620/Traffic-Violation-Detection-and-E-Challan-System.git
cd Traffic-Violation-Detection-and-E-Challan-System
```
Install Git first if needed: `winget install Git.Git` (Windows) or `sudo apt install git` (Ubuntu).

## 14. Share it on the web (free)

Anyone with the link can open the GUI, so both ways below run in **public mode** (`WLD_PUBLIC=1`): a separate demo database (`data/echallan_public.db`), no SMS gateway settings and no real SMS. Your registered vehicles and phone numbers stay hidden. Your own GUI (`run_gui.bat`) is not affected.

| | Streamlit Community Cloud | ngrok from your laptop |
|---|---|---|
| Runs on | free shared CPU (ONNX model) | your PC (RTX GPU) |
| Link | permanent `yourname.streamlit.app` | free dev domain `*.ngrok-free.dev` |
| Features | wrong-lane check, lanes, rules, dashboard | everything (tracking, wrong way, speed, plates, e-challan demo) |
| Laptop must be on | no | yes, and online |
| Limits | sleeps after 12 h idle; about 116 ms per frame, so the demo checks the first 20 s, every 3rd frame | 1 GB/month, 20,000 requests/month, warning page ("Visit Site") |

**Can the whole project run on free web hosting?** The demo (upload a video, mark lanes, detect): yes. Training and the datasets (tens of GB): no, they stay on your laptop or free Colab/Kaggle GPUs.

**A. Streamlit Community Cloud**
1. Make the light model once (cmd, `.venv` active): `python scripts/23_export_onnx.py` (must end with `PASS`). Skip this if `models/best.onnx` is already in the repo.
2. Test locally: `streamlit run web/streamlit_app.py`, then choose `models/best.onnx` under *Advanced → Model weights*. The sidebar must say "CPU (ONNX Runtime, web version)".
3. Push to GitHub (section 13).
4. https://share.streamlit.io -> sign in with GitHub -> Create app -> your repository, branch `main`, main file **`web/streamlit_app.py`** -> Advanced settings: Python 3.12 -> Deploy.
5. Streamlit uses `web/requirements.txt` (light) because it sits next to the main file.
6. Put the link on your slide. Open it 10 minutes before presenting.

**B. ngrok**
1. `winget install ngrok.ngrok`, then sign up at https://ngrok.com and run `ngrok config add-authtoken YOUR_TOKEN`.
2. Optional fixed link: ngrok dashboard -> Domains -> copy your dev domain, then in cmd `set NGROK_DOMAIN=your-name.ngrok-free.dev`.
3. Double-click `run_ngrok.bat`. It starts the GUI and prints the public link. Keep the laptop plugged in and awake.

Backup for the presentation: record a screen video of a local run (`run_gui.bat`).

## 15. Documents

| File | What |
|---|---|
| `docs/Final_Report.docx` | **the final report**: proposal, extensions, results, limits |
| `docs/Presentation.pptx` | **the slides** |
| `docs/IEEE_paper_1page.tex` | one-page IEEE-format paper: parameters, results, comparison with related papers |
| `docs/Project_Report.tex` | the earlier 8-page project report |

The two `.tex` documents were written before tracking, wrong-way, speed and plates were added. Their old PDFs said that frames of all 100 sequences were trained on, which is a mistake (section 12): it is corrected in the `.tex` files, so make new PDFs from them (e.g. upload `docs/` to https://www.overleaf.com). The old PDFs are not included.

Related-paper numbers are as reported by their authors; tasks, data and splits differ, so they are context, not a ranking.
