# Wrong-Lane Detection GUI

A small web app that runs on your own computer: you **upload a traffic video**, **mark the lanes** (by hand with 4
clicks per lane, or let the program find them from the traffic), set **which vehicles may use each lane**, and the
program **flags Bikes/HTVs that stay in lanes they may not use** longer than the grace period. You get an annotated
video, a list of violations (also as CSV) and a snapshot of each one.

The page shows three numbered steps with a progress bar at the top: **1 Upload video → 2 Mark lanes & rules →
3 Detect violations**.

---

## 1. One-time setup

Full step-by-step instructions (Windows and Linux) are in [README.md](README.md#2-setup-on-windows). In short:

| | Windows | Linux |
|---|---|---|
| with conda (recommended) | double-click **`setup_env.bat`** | `conda env create -f environment.yml` |
| without conda | double-click **`setup_venv.bat`** | `python -m venv .venv` + `pip install -r requirements.txt` |

Both create the environment **`Lane_voilation`** (conda) or **`.venv`** with exactly the tested package versions
(`environment.yml` / `requirements.txt`). PyTorch comes with CUDA 12.8, which RTX 50xx cards need. ffmpeg does not
have to be installed: the `imageio-ffmpeg` package brings its own copy, so result videos play in the browser.

---

## 2. Start the GUI

| Windows | Linux |
|---|---|
| double-click **`run_gui.bat`** | `bash run_gui.sh` |

Or by hand, in a terminal (Windows: *Anaconda Prompt*) inside the project folder:
```bash
conda activate Lane_voilation
python -m streamlit run lane_gui.py
```
The browser opens **http://localhost:8501** (open it yourself if it doesn't). Stop the GUI by closing the window
(Windows) or with **Ctrl+C** in the terminal.

---

## 3. Using it

1. **Upload a video** (any length, up to 4 GB). Its length, frame rate and size are shown under the upload box.
2. **Mark the lanes** – **✏️ Manual lane marking opens by itself** for every new video. If the video already has
   saved lanes (same file name), they are shown below the marking box: mark new ones to replace them, or press
   **Cancel** to keep them. The two buttons:

   | Button | What it does | Best for |
   |---|---|---|
   | **🤖 Automatic lane detection** | Watches the traffic (up to the first 2 minutes) and works out the lanes by itself (section 4) | busy roads, e.g. the highway videos MVI_40191 / MVI_40241 |
   | **✏️ Manual lane marking** | Type **how many lanes** you will mark, then click the **4 corners of lane 1** (any order – they are sorted into a proper shape), then the 4 corners of lane 2, and so on. A finished lane is filled in colour and labelled L1, L2, …; the message above the picture always says *"Lane k of N: click corner j of 4"*. When all lanes are marked press **Use these lanes**. *Undo last point* / *Clear all lanes* / *Cancel* | short clips, little traffic, pavements/service roads with traffic, or whenever the automatic lanes look wrong |

   You then see a picture of the lanes (**green = all vehicles**, **red = LTV only**, **orange = any other mix**;
   yellow dots = where vehicles drove, after automatic detection), how the lanes were found (*found automatically*,
   **low confidence** → use manual marking, or *manual lane marking*) and how long vehicles normally stay in a lane
   area. Everything is saved in `configs/auto/<video>.json`, so next time it loads instantly.

   **The picture you mark on** is a real frame of the video (sharp, as in the video). It starts at the frame with the
   fewest vehicles; move the **Picture to mark on** slider to pick another frame where the lane lines are easy to
   see – your points stay. The lane picture after **Use these lanes** is drawn on the same frame. (Before, a blend
   of 15–25 frames was used to hide the cars, which smeared the road and made it blurry.)

   **Manual marking tips:** mark lanes **in order from the kerb (slow lane) outwards** – the default rule counts
   lanes in click order (L1, L2 = open to all, L3+ = LTV only), but you can change every lane in the rules table
   anyway. Put the two bottom corners at the bottom edge of the picture (corners within 6 % of it snap onto it) and
   the two **top corners as far up the road as you can still see the lane lines**; neighbouring lanes should share
   their edge (click the same painted line). A vehicle belongs to the lane that covers most of the lower half of its
   box (see *Which lane is a vehicle in?* below), so a vehicle mostly outside the marked lanes gets no lane and is
   never flagged. Make the kerb-side lane as wide as the real lane (up to the kerb), or buses there get counted in
   the next lane.

   **Which lane is a vehicle in? (area rule)** For every vehicle the program measures how much of the **lower half
   of its box** (the part standing on the road) lies inside each lane, and picks the lane with the **largest share**.
   A vehicle that only touches the next lane with a small part of its box stays in the lane holding most of it. If
   less than half of that part is on marked lanes at all (parked cars, pavement, other side of the road), the
   vehicle is in no lane. In the result video the thin line across each box marks that lower half.
   *Why not IoU?* A lane is many times bigger than a box, so IoU (overlap ÷ union) mostly measures the lane's size
   and would favour narrow lanes; the share of the box inside each lane compares lanes fairly.
   *Why the lower half?* The top of a tall vehicle (bus, truck) leans over the next lane in perspective. Using the
   whole box lost the real truck violation in MVI_40191 and added a false one in MVI_40241.

   | Video (your lanes, suggested grace) | old rule: bottom-centre point | area rule |
   |---|---|---|
   | MVI_40191 | 1 (truck in C3) | 1 (same) |
   | MVI_40241 | 2 (trucks in G4, G3) | 2 (same) |
   | MVI_20011, 20012, 20032, 20034 | 0 | 0 |
   | MVI_63525 | 3 – incl. the bus standing at the bus stop flagged in L2 for 15 s | 2 – bus at the stop correctly in L3 |
   | MVI_63525 with L3 marked up to the kerb | 3 | 1 |

   Limit: a box is an upright rectangle. A long bus seen diagonally at the edge of the picture (MVI_63525, bus pulling
   away) has a box that also covers empty road of the next lane, so it can still be counted there for 1–2 s.

   **Why the top corners matter (example MVI_20011).** With the top corners about a third of the way down the
   picture (y ≈ 180 of 540), a box truck that drove in the LTV-only lane L2 for ~8 s was inside the marked
   area for only 1.9 s at the very end. In those frames the model called it HTV in only about half of them (a box truck
   is between LTV and HTV), and the timer restarts after 5 frames without an HTV, so its longest stay was 1.08 s
   → 0 violations at grace 1.5 s. The same lanes extended up to y ≈ 80 catch it (L2, HTV, 6.4–9.7 s) at grace
   1.5 s and 3 s. With a 10 s grace period it can never be caught in this short view.

   **Lane rules (both methods)** – the table under the picture lists every lane with three tick boxes:
   **Bike / LTV / HTV** = which vehicles may use that lane. Untick HTV and Bike for an *LTV only* lane, untick only
   Bike for an *LTV + HTV* lane, tick all three for an open lane. You can also rename a lane (e.g. "fast lane").
   Press **💾 Save lane rules**: the picture, the saved config and the next violation run use the new rules.
   New lanes start as: **L1, L2 open to all, L3 and higher LTV only** (the proposal rule) - change any of them here.
   **Deleting a lane:** tick the **🗑** box (first column) of every lane that was added or detected wrongly (e.g. an
   automatic lane on the pavement) and press **💾 Save lane rules** – those lanes disappear from the picture and the
   saved config; the other lanes keep their names and rules. At least one lane must stay. Run **Detect violations**
   again afterwards. (A deleted lane can only come back by marking or detecting the lanes again.)
   A violation is any vehicle staying longer than the grace period in a lane its class is not ticked for.
3. **Violations** – set the **grace period** (pre-filled with the value suggested for this video) and click
   **▶ Detect violations**. You get the annotated video, the number of violations, detection speed, a
   list of violations (**⬇ Download violations (CSV)**) and a snapshot of each violation. When there are **0 violations** a *Closest cases* table shows,
   per lane, the longest time a not-allowed vehicle stayed there – if that is just under the grace period, extend
   the lanes further up the road or lower the grace period (it is also saved in `summary.json` as
   `longest_restricted_stay`).

**Sidebar settings**
| Setting | Meaning |
|---|---|
| Detection confidence | lower = more vehicles found (also helps lane finding), higher = fewer false boxes |
| Traffic to check (automatic lanes) | **One way: coming toward the camera** (default), **One way: going away from the camera**, or **Both directions**. One way = automatic lane detection makes lanes `L1, L2, …` only for that direction and ignores the other side of the road (no `C`/`G` lanes). With right-hand traffic the vehicles coming toward the camera use the left carriageway. Pick the direction per video: e.g. in MVI_40241 the trucks in the fast lanes drive *away* from the camera |
| Show vehicles outside the lanes | off (default): the result video only boxes vehicles inside your lanes – the other side of the road, pavements and parking are not shown. Vehicles outside every lane are never checked, whatever this setting |
| Advanced → Model weights | `models/best.pt` (your trained Bike/LTV/HTV model) or `yolov8s.pt` (COCO baseline) |
| Advanced → Image size | 960 (default) finds small, far vehicles better than 640; 1280 is slower |

**Fixed settings** (not in the sidebar any more, change them at the top of `lane_gui.py` if needed):
`DRIVING_SIDE = "right"` – right-hand traffic as in the UA-DETRAC videos (China); set `"left"` for Pakistan. It only
decides which edge is the kerb for *automatic* lanes (hand-marked lanes are numbered in click order).
`OPEN_LANES = 2` – new lanes start as L1, L2 open to all, the rest LTV only.

Changing the model or *Traffic to check* marks *automatic* lanes as out of date – click
**🤖 Automatic lane detection** again (lanes you marked by hand or whose rules you edited are kept as they are).

---

## 4. How the lanes are found (no clicking, no guessing)

The lanes are **learnt from how the vehicles in the video actually drive** (`wld/autolanes.py`):

1. **Follow vehicles.** The detector runs on every 2nd frame and each vehicle is followed for a few frames
   (box overlap). Parked vehicles, vehicles much slower than the traffic (parking areas, service roads) and Bikes
   (they ride at the road edge) are not used to learn lanes. Positions very close to the vanishing point are too
   noisy and are left out too.
2. **Vanishing point.** On a straight road the paths of all vehicles point at one spot, the road's vanishing
   point. It is found with robust least squares (outlier paths, e.g. lane changes, are down-weighted).
3. **Perspective-correct lane position.** Seen from the vanishing point, each lane is a wedge. Every
   vehicle's anchor (bottom-centre of its box) is slid along its
   ray to the bottom of the image. Vehicles of the same lane land on the same spot, near or far.
4. **Lanes = clusters.** Vehicles are split by direction (coming toward / going away from the camera). For each
   direction the positions are clustered (kernel-density peaks). The lane width is the spacing that best fits the
   clusters *and* is plausible for the vehicle size (lanes measured 1.2–1.7 × a vehicle's box width), lane edges are
   put midway between neighbouring lanes, an empty lane between two busy ones is filled in, and a gap wider than
   ~2.5 lanes is treated as a separator (green belt, service road): only the busiest block of lanes is kept.
5. **Numbering and rules.** Using the driving side (fixed: right-hand traffic), lanes are numbered from the kerb:
   lane 1 = slow lane. Lanes 1–2 allow all classes, the others LTV only (change them in the lane-rules table).

**Lane names:** one way (default): `L1, L2, …` from the kerb, only for the chosen direction. With *Both directions*:
`C1, C2, …` = lanes of traffic **C**oming toward the camera, `G1, G2, …` = traffic **G**oing away (ids 1, 2, … and
11, 12, … in the config file). Changing *Traffic to check* marks automatic lanes as out of date – press
**🤖 Automatic lane detection** again.

**Confidence check.** Lanes count as *learnt automatically* only when every direction had at least 50 followed
vehicles and at most 6 lanes were found. Otherwise (short clips, little traffic near the camera, cars on pavements
or service roads) the result is marked **low confidence** and the GUI asks you to mark the lanes by hand (4 corners per lane, see above).
If neither direction has 8 usable vehicles, painted lane markings are tried first (vehicle-free background from the
median of 25 frames → thin bright lines pointing at the vanishing point, one lane-width apart).

**Why it fails on some videos (e.g. the urban MVI_200xx clips).** The method can only find a lane that enough
vehicles drove along, close enough to the camera to measure. The urban clips break this:

| Problem in the clip | Effect on the lanes |
|---|---|
| Short (17–37 s), only ~20–30 main-road vehicles per direction | too few points per lane: empty lanes vanish, two lanes merge into one cluster |
| Cars/bikes on pavements, parking bays, service roads, bus stops | these form their own "lane" clusters next to the road |
| Most vehicles are far away, near the vanishing point | a few pixels of box jitter there = a whole lane width of error at the bottom of the image |
| Buses stop at the bus stop, cars queue | stopped vehicles give no direction, so their positions are dropped or pull the vanishing point |
| Oblique / high camera view | box width no longer matches lane width, so the lane-width guess is off |
| Haze, faint or missing paint (MVI_20032) | the painted-marking fallback finds no clean lines either |

The highway clips (MVI_40191 / MVI_40241: 351 and 383 followed vehicles, straight road, camera looking along it)
have none of these problems, and there the lanes are found correctly. This is also why real traffic-enforcement
cameras are calibrated **once by hand** when installed – the camera does not move, so 12 clicks are enough for
every later video. A better automatic method would need a lane-marking segmentation network (e.g. trained on
CULane/TuSimple), which is outside this project.

**Grace period.** A camera only sees a short stretch of road: in the UA-DETRAC videos vehicles cross the view
in about 2–8 s, so a 10 s grace period is (almost) never exceeded there. The GUI measures how long vehicles stay
in one lane area and suggests **40 %** of that time. On the test videos this catches the HTVs driving through
LTV-only lanes and ignores short visits. Use 10 s for footage of slow traffic or a long view of the road.

---

## 5. Where the results go

| What | Where |
|---|---|
| Lane config + preview picture | `configs/auto/<video>.json`, `configs/auto/<video>_preview.jpg` |
| Uploaded videos | `outputs_gui/uploads/` |
| Annotated video, violations, snapshots, summary | `outputs_gui/<video>/` (`annotated_h264.mp4` plays in a browser, `annotated.mp4` in VLC) |

The lane configs work with every other script, e.g. (Windows: `\` instead of `/` also works)
```bash
python scripts/11_detect_violations.py --source data/raw/test_videos/MVI_40191.mp4 --lanes configs/auto/MVI_40191.json --grace 3
```

---

## 6. Without the GUI (terminal)

In a terminal inside the project folder (Windows: *Anaconda Prompt*, or the `.venv` activated with
`.venv\Scripts\activate`):
```bash
conda activate Lane_voilation
python scripts/11_detect_violations.py --source data/raw/test_videos/MVI_40191.mp4 --lanes configs/auto/MVI_40191.json --grace 3
python scripts/16_auto_lanes.py --source data/raw/test_videos          # automatic lanes for every test video
python scripts/16_auto_lanes.py --source my_clip.mp4 --direction going   # one way, traffic going away (default: coming)
python scripts/16_auto_lanes.py --source my_clip.mp4 --direction both    # C1.. and G1.. lanes
python scripts/16_auto_lanes.py --source my_clip.mp4 --driving-side left # left-hand traffic (Pakistan)
```
Careful: `16_auto_lanes.py` overwrites `configs/auto/<video>.json` (your marked lanes for that video).

---

## 7. Results on the test videos

Final check of the package (RTX 4070 Laptop, `models/best.pt`, confidence 0.4, image size 960, area rule), with the
**lanes and rules saved in `configs/auto/`** and each video's suggested grace period. Change a lane or rule in the
GUI and the result changes with it.

| Video | Lanes (as saved) | Grace | Violations | Speed |
|---|---|---|---|---|
| MVI_20011 | 3, hand-marked: L1 all, L2/L3 LTV only | 1.1 s | 0 (closest: HTV 0.9 s in L2) | 123 FPS |
| MVI_20012 | 3, hand-marked: L1 all, L2 Bike+LTV, L3 LTV only | 2.0 s | 0 | 133 FPS |
| MVI_20032 | 3, hand-marked: L1/L2 LTV only, L3 all | 0.7 s | 0 (only cars in this clip) | 111 FPS |
| MVI_20034 | 3, hand-marked: L1 all, L2/L3 LTV only | 3.0 s | 0 (closest: HTV 0.4 s in L2) | 128 FPS |
| MVI_39501 | automatic, low confidence (both directions, C1-C4, G1-G2) | 1.9 s | 1 (HTV in C4) - mark these lanes by hand | 120 FPS |
| MVI_40191 | automatic, high confidence (one way, L1-L4) | 3.2 s | 1 (truck in L3, 14.6-22.1 s) | 154 FPS |
| MVI_40241 | 4, hand-marked: L1 all, L2-L4 LTV only | 1.8 s | 0 (closest: HTV 1.8 s in L3) | 160 FPS |
| MVI_63525 | 3, hand-marked: L1/L2 LTV only, L3 all | 3.0 s | 1 (bus at the bus stop in L1, which is set to LTV only) | 158 FPS |

MVI_20012, MVI_20034, MVI_39501 and MVI_63525 were never trained on (validation-only sequences). MVI_20011, MVI_20032,
MVI_40191 and MVI_40241 had some frames in the training set, so the detector has seen those cameras before
(mention it in the report).

---

## 8. Limits and troubleshooting

| Situation | What to do |
|---|---|
| *"only N moving vehicles could be followed"* | the clip has almost no traffic: use a longer/busier video, lower the confidence, or draw lanes by hand |
| Lanes look shifted, merged or on the pavement | press **✏️ Manual lane marking** and click 4 corners per lane |
| A lane has the wrong rule (e.g. HTVs should be allowed) | tick/untick Bike / LTV / HTV in the lane-rules table and press **💾 Save lane rules** |
| 0 violations although an HTV clearly drives in an LTV-only lane | look at *Closest cases*: the vehicle was inside the marked lane for less than the grace period. Mark the lanes further up the road, or lower the grace period |
| Automatic detection found extra lanes (pavement, parking, service road) | tick 🗑 for those lanes in the lane-rules table and press 💾 Save lane rules |
| A click landed in the wrong place | *Undo last point* (or *Clear all lanes* to start again) |
| Curved road, roundabout, junction | the method assumes a roughly straight road seen along its length; draw lanes by hand |
| Camera moves/shakes a lot | lanes are found once per video; a moving camera breaks both lanes and violations |
| Wrong lanes are red/green | tick/untick Bike / LTV / HTV for those lanes in the lane-rules table and save |
| `Port 8501 is already in use` | another GUI is running: close its window, or `python -m streamlit run lane_gui.py --server.port 8502` |
| `torch.cuda.is_available()` is False | the GPU build of PyTorch isn't installed or the NVIDIA driver is missing; it still runs on CPU, slower |
| Video doesn't play in the browser | `pip install imageio-ffmpeg` (part of the setup) makes the browser copy `annotated_h264.mp4`; or open `annotated.mp4` in VLC |
| Windows: *"... is open in another program"* when detecting | close the result video in your video player, then press Detect violations again |
| Upload refused (too big) | raise `maxUploadSize` in `.streamlit/config.toml` |

**Files of the GUI:** `lane_gui.py`, `.streamlit/config.toml`, `run_gui.bat` / `run_gui.sh`, `wld/autolanes.py`
(automatic lanes), `wld/lanes.py` (lanes, rules, area rule), `wld/engine.py` (video loop), `scripts/16_auto_lanes.py`,
this file.
