# System evaluation (automatic ground truth from UA-DETRAC)

19 videos (15 held out), 12.54 min; lanes: 7 marked by hand, 12 found automatically (not checked). Matching tolerance 1 s. Grace per video as in the GUI. Bike alarms (not scorable, UA-DETRAC has no motorbike labels): 0.

## Rules: configured (lane rules saved in the GUI) - 18 true violations

**all videos**

| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| Annotated boxes, no tracking | 16 | 16 | 0 | 2 | 1.000 | 0.889 | 0.941 | 0.00 | -0.02 |
| YOLO, no tracking (current system) | 20 | 14 | 6 | 4 | 0.700 | 0.778 | 0.737 | 4.79 | -0.08 |
| YOLO + ByteTrack + class vote | 22 | 16 | 6 | 2 | 0.727 | 0.889 | 0.800 | 4.79 | -0.03 |
| YOLO + ByteTrack, no class vote | 22 | 15 | 7 | 3 | 0.682 | 0.833 | 0.750 | 5.58 | -0.02 |
| YOLO + BoT-SORT + class vote | 22 | 16 | 6 | 2 | 0.727 | 0.889 | 0.800 | 4.79 | -0.03 |
| YOLO + OC-SORT + class vote | 22 | 16 | 6 | 2 | 0.727 | 0.889 | 0.800 | 4.79 | -0.03 |

**seen videos**

| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| Annotated boxes, no tracking | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.00 | 0.03 |
| YOLO, no tracking (current system) | 1 | 1 | 0 | 1 | 1.000 | 0.500 | 0.667 | 0.00 | 0.00 |
| YOLO + ByteTrack + class vote | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.00 | -0.01 |
| YOLO + ByteTrack, no class vote | 1 | 1 | 0 | 1 | 1.000 | 0.500 | 0.667 | 0.00 | 0.00 |
| YOLO + BoT-SORT + class vote | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.00 | -0.01 |
| YOLO + OC-SORT + class vote | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.00 | -0.01 |

**held-out videos**

| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| Annotated boxes, no tracking | 14 | 14 | 0 | 2 | 1.000 | 0.875 | 0.933 | 0.00 | -0.03 |
| YOLO, no tracking (current system) | 19 | 13 | 6 | 3 | 0.684 | 0.812 | 0.743 | 6.98 | -0.08 |
| YOLO + ByteTrack + class vote | 20 | 14 | 6 | 2 | 0.700 | 0.875 | 0.778 | 6.98 | -0.03 |
| YOLO + ByteTrack, no class vote | 21 | 14 | 7 | 2 | 0.667 | 0.875 | 0.757 | 8.15 | -0.02 |
| YOLO + BoT-SORT + class vote | 20 | 14 | 6 | 2 | 0.700 | 0.875 | 0.778 | 6.98 | -0.03 |
| YOLO + OC-SORT + class vote | 20 | 14 | 6 | 2 | 0.700 | 0.875 | 0.778 | 6.98 | -0.03 |

**held-out videos by weather** (F1, true violations in brackets)

| Weather | Videos | Annotated boxes, no tracking | YOLO, no tracking (current system) | YOLO + ByteTrack + class vote |
|---|---|---|---|---|
| cloudy | 3 | 0.941 (9) | 0.737 (9) | 0.700 (9) |
| night | 3 | 1.000 (1) | 0.500 (1) | 0.500 (1) |
| rainy | 2 | 0.889 (5) | 0.800 (5) | 1.000 (5) |
| sunny | 7 | 1.000 (1) | 1.000 (1) | 1.000 (1) |

## Rules: htv_banned (HTV not allowed in any lane) - 34 true violations

**all videos**

| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| Annotated boxes, no tracking | 27 | 27 | 0 | 7 | 1.000 | 0.794 | 0.885 | 0.00 | -0.27 |
| YOLO, no tracking (current system) | 34 | 25 | 9 | 9 | 0.735 | 0.735 | 0.735 | 7.18 | -0.29 |
| YOLO + ByteTrack + class vote | 41 | 31 | 10 | 3 | 0.756 | 0.912 | 0.827 | 7.98 | -0.02 |
| YOLO + ByteTrack, no class vote | 40 | 30 | 10 | 4 | 0.750 | 0.882 | 0.811 | 7.98 | 0.22 |
| YOLO + BoT-SORT + class vote | 41 | 31 | 10 | 3 | 0.756 | 0.912 | 0.827 | 7.98 | -0.02 |
| YOLO + OC-SORT + class vote | 41 | 31 | 10 | 3 | 0.756 | 0.912 | 0.827 | 7.98 | -0.02 |

**seen videos**

| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| Annotated boxes, no tracking | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.00 | 0.03 |
| YOLO, no tracking (current system) | 1 | 1 | 0 | 1 | 1.000 | 0.500 | 0.667 | 0.00 | 0.00 |
| YOLO + ByteTrack + class vote | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.00 | -0.01 |
| YOLO + ByteTrack, no class vote | 1 | 1 | 0 | 1 | 1.000 | 0.500 | 0.667 | 0.00 | 0.00 |
| YOLO + BoT-SORT + class vote | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.00 | -0.01 |
| YOLO + OC-SORT + class vote | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.00 | -0.01 |

**held-out videos**

| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| Annotated boxes, no tracking | 25 | 25 | 0 | 7 | 1.000 | 0.781 | 0.877 | 0.00 | -0.30 |
| YOLO, no tracking (current system) | 33 | 24 | 9 | 8 | 0.727 | 0.750 | 0.738 | 10.47 | -0.30 |
| YOLO + ByteTrack + class vote | 39 | 29 | 10 | 3 | 0.744 | 0.906 | 0.817 | 11.64 | -0.02 |
| YOLO + ByteTrack, no class vote | 39 | 29 | 10 | 3 | 0.744 | 0.906 | 0.817 | 11.64 | 0.22 |
| YOLO + BoT-SORT + class vote | 39 | 29 | 10 | 3 | 0.744 | 0.906 | 0.817 | 11.64 | -0.02 |
| YOLO + OC-SORT + class vote | 39 | 29 | 10 | 3 | 0.744 | 0.906 | 0.817 | 11.64 | -0.02 |

**held-out videos by weather** (F1, true violations in brackets)

| Weather | Videos | Annotated boxes, no tracking | YOLO, no tracking (current system) | YOLO + ByteTrack + class vote |
|---|---|---|---|---|
| cloudy | 3 | 0.848 (19) | 0.743 (19) | 0.829 (19) |
| night | 3 | 1.000 (1) | 0.500 (1) | 0.500 (1) |
| rainy | 2 | 0.889 (5) | 0.727 (5) | 0.909 (5) |
| sunny | 7 | 0.923 (7) | 0.800 (7) | 0.800 (7) |

## Rules: bus_lane (kerb lane of each direction bus/truck only (LTV not allowed)) - 129 true violations

**all videos**

| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| Annotated boxes, no tracking | 74 | 65 | 9 | 64 | 0.878 | 0.504 | 0.640 | 7.18 | -0.87 |
| YOLO, no tracking (current system) | 73 | 57 | 16 | 72 | 0.781 | 0.442 | 0.564 | 12.76 | -1.02 |
| YOLO + ByteTrack + class vote | 141 | 122 | 19 | 7 | 0.865 | 0.946 | 0.904 | 15.15 | -0.01 |
| YOLO + ByteTrack, no class vote | 140 | 122 | 18 | 7 | 0.871 | 0.946 | 0.907 | 14.36 | -0.01 |
| YOLO + BoT-SORT + class vote | 143 | 124 | 19 | 5 | 0.867 | 0.961 | 0.912 | 15.15 | -0.02 |
| YOLO + OC-SORT + class vote | 143 | 124 | 19 | 5 | 0.867 | 0.961 | 0.912 | 15.15 | -0.02 |

**seen videos**

| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| Annotated boxes, no tracking | 29 | 22 | 7 | 28 | 0.759 | 0.440 | 0.557 | 17.75 | -1.38 |
| YOLO, no tracking (current system) | 27 | 19 | 8 | 31 | 0.704 | 0.380 | 0.494 | 20.28 | -1.61 |
| YOLO + ByteTrack + class vote | 56 | 47 | 9 | 3 | 0.839 | 0.940 | 0.887 | 22.82 | 0.04 |
| YOLO + ByteTrack, no class vote | 56 | 47 | 9 | 3 | 0.839 | 0.940 | 0.887 | 22.82 | 0.04 |
| YOLO + BoT-SORT + class vote | 57 | 48 | 9 | 2 | 0.842 | 0.960 | 0.897 | 22.82 | 0.04 |
| YOLO + OC-SORT + class vote | 57 | 48 | 9 | 2 | 0.842 | 0.960 | 0.897 | 22.82 | 0.04 |

**held-out videos**

| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| Annotated boxes, no tracking | 45 | 43 | 2 | 36 | 0.956 | 0.544 | 0.694 | 2.33 | -0.62 |
| YOLO, no tracking (current system) | 46 | 38 | 8 | 41 | 0.826 | 0.481 | 0.608 | 9.31 | -0.72 |
| YOLO + ByteTrack + class vote | 85 | 75 | 10 | 4 | 0.882 | 0.949 | 0.915 | 11.64 | -0.05 |
| YOLO + ByteTrack, no class vote | 84 | 75 | 9 | 4 | 0.893 | 0.949 | 0.920 | 10.47 | -0.05 |
| YOLO + BoT-SORT + class vote | 86 | 76 | 10 | 3 | 0.884 | 0.962 | 0.921 | 11.64 | -0.06 |
| YOLO + OC-SORT + class vote | 86 | 76 | 10 | 3 | 0.884 | 0.962 | 0.921 | 11.64 | -0.05 |

**held-out videos by weather** (F1, true violations in brackets)

| Weather | Videos | Annotated boxes, no tracking | YOLO, no tracking (current system) | YOLO + ByteTrack + class vote |
|---|---|---|---|---|
| cloudy | 3 | 0.500 (9) | 0.308 (9) | 0.857 (9) |
| night | 3 | 0.750 (5) | 0.750 (5) | 0.889 (5) |
| rainy | 2 | 0.833 (26) | 0.800 (26) | 0.941 (26) |
| sunny | 7 | 0.607 (39) | 0.508 (39) | 0.916 (39) |
