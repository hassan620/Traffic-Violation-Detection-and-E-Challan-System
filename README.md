# Traffic Violation Detection and E-Challan System

**Wrong-lane, wrong-way and overspeeding detection with number-plate OCR and automatic e-challans**

![A truck enters a cars-only lane: yellow during the grace period, then red as a violation](docs/images/demo.gif)

*A truck drives in a cars-only lane: **yellow** during the grace period, **red** once it is a violation. Cars over the speed limit turn **orange**.*

## Overview

Traffic rules are hard to enforce by watching cameras all day. This system watches the video instead: it detects and tracks every vehicle, checks it against the rules of its lane, and issues an e-challan with picture evidence for each offence.

Vehicles are sorted into three classes: **Bike**, **LTV** (cars, vans, pickups) and **HTV** (buses, trucks).

| Feature | What it does |
|---|---|
| **Wrong lane** | Flags a vehicle that stays in a lane its class may not use, after a grace period for overtaking |
| **Overspeeding** | Estimates each vehicle's speed in km/h from the lane geometry |
| **Wrong way** | Flags a vehicle moving against its lane's direction |
| **Number-plate OCR** | Reads the plate of every offender, and sends unclear plates to manual review |
| **E-challan and SMS** | Creates a printable challan with the fine and evidence, and messages the owner |

## How it works

![Pipeline: video, YOLOv8s, BoT-SORT tracking, lane check, three rules, plate reader, e-challan, SMS](docs/images/pipeline.png)

A fine-tuned **YOLOv8s** model finds the vehicles and **BoT-SORT** gives each one an ID. The lower half of its box decides which lane it is in. Three checks then run side by side, and every offence goes on to the plate reader, the challan database and the owner's SMS.

## Inside the app

The screens below come from one real run on a 100-second highway clip.

### 1. Mark the lanes and set the rules

Click the four corners of each lane, then tick which vehicles may use it. Speed limits, grace period and fines are set on the same dashboard. Lanes can also be found automatically from the traffic.

<table>
  <tr>
    <td width="48%"><img src="docs/images/app_lane_marking.jpg" alt="Marking four lanes on the video frame"></td>
    <td width="52%"><img src="docs/images/app_rules.jpg" alt="Lane rules, grace period and challan amounts"></td>
  </tr>
</table>

### 2. Detect violations

The result video shows each vehicle's ID, class, lane and speed. In this clip the system counted **152 vehicles** and raised **15 offences**: 1 truck in a cars-only lane and 14 cars above 80 km/h.

![Detection results: counters, annotated video, violation list and snapshots](docs/images/app_detect.jpg)

### 3. Review the dashboard

Traffic per lane, the spread of speeds against the limit, and a timeline of every alarm.

![Dashboard: vehicles per lane, speed histogram and alarm timeline](docs/images/app_dashboard.jpg)

### 4. Issue the e-challan

Each offence becomes a challan with its snapshot, fine and due date, and the owner gets an SMS.

![E-challan with evidence picture, plate, owner and fine](docs/images/app_echallan.jpg)

<p align="center"><img src="docs/images/app_sms.jpg" width="60%" alt="The SMS the vehicle owner receives"></p>

*Plates in this clip are too small for OCR, so these challans went through manual review. The plates, owners and phone numbers shown are made up.*

## Results

Tested on UA-DETRAC videos, mostly ones the model never saw in training.

| Part | Result |
|---|---|
| Vehicle detector | precision **0.94**, recall **0.90**, mAP@0.5 **0.94** |
| Wrong-lane detection, dense traffic | F1 **0.91** with tracking, 0.56 without |
| Wrong-way detection | recall **0.93**, F1 **0.95** |
| Speed estimation (synthetic camera) | error below **0.5 %** |
| Plate OCR (synthetic plates) | **90 %** read exactly when letters are 10 px or taller |
| Processing speed (RTX 4070 Laptop) | about **33 FPS** end to end with every feature on |

<p align="center"><img src="reports/figures/violation_f1.png" width="70%" alt="Violation F1 score with and without tracking for three rule sets"></p>

Tracking helps most in dense traffic, where vehicles hide each other. The method and all numbers are in the [evaluation report](reports/EVALUATION.md).

## Quick start

```bash
git clone https://github.com/hassan620/Traffic-Violation-Detection-and-E-Challan-System.git
cd Traffic-Violation-Detection-and-E-Challan-System
bash setup_env.sh    # once, downloads about 3 GB
bash run_gui.sh      # then open http://localhost:8501
```

On Windows, double-click `setup_env.bat` once, then `run_gui.bat`. Four sample videos are included. An NVIDIA GPU is recommended, but the CPU works too.

## Project structure

```
├── lane_gui.py, gui/   the Streamlit app and its pages
├── wld/                core library: tracking, lanes, speed, plates, challans
├── models/             trained detector (PyTorch and ONNX) and plate-reading models
├── scripts/            training, command-line detection, evaluation
├── configs/            lanes and rules for each camera view
├── reports/            evaluation results and charts
└── docs/               user guide, final report, slides
```

**Built with** Python · PyTorch · YOLOv8 · BoT-SORT · OpenCV · ONNX Runtime · Streamlit · SQLite

**Read more:** [User guide](docs/GUIDE.md) · [App manual](GUI_README.md) · [Evaluation](reports/EVALUATION.md) · [Final report](docs/Final_Report.docx) · [Slides](docs/Presentation.pptx)

---

**Author:** Hassan Akhtar · Demo footage: [UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac) benchmark
