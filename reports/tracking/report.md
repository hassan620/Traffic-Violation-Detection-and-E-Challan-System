# Tracking, counting and detection on held-out UA-DETRAC sequences

17 sequences never used for training, 15041 frames. Ground truth = UA-DETRAC annotations (no hand labelling). IoU >= 0.5.

| Tracker | Weather | Seq. | MOTA | IDF1 | ID switches (per 100 vehicles) | Mostly tracked | Mostly lost | Count in lanes: error (counted vs annotated) | Per-lane count error | Whole-frame count error* | Detection mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bytetrack | all | 17 | 0.806 | 0.888 | 104 (12.4) | 93.7% | 0.6% | +14.9% (694 vs 604, 15 seq.) | 16.6% | +46.0% | 0.942 |
| bytetrack | cloudy | 4 | 0.839 | 0.884 | 24 (15.2) | 88.0% | 0.6% | +50.5% (152 vs 101, 3 seq.) | 52.5% | +73.4% | 0.928 |
| bytetrack | night | 3 | 0.946 | 0.970 | 4 (4.0) | 92.1% | 3.0% | +5.9% (90 vs 85, 3 seq.) | 8.2% | +5.0% | 0.977 |
| bytetrack | rainy | 3 | 0.778 | 0.870 | 52 (17.7) | 92.5% | 0.3% | +3.7% (198 vs 191, 2 seq.) | 5.8% | +28.9% | 0.896 |
| bytetrack | sunny | 7 | 0.736 | 0.874 | 24 (8.5) | 98.6% | 0.0% | +11.9% (254 vs 227, 7 seq.) | 12.8% | +62.9% | 0.955 |
| botsort | all | 17 | 0.802 | 0.888 | 65 (7.8) | 93.7% | 0.6% | +12.1% (677 vs 604, 15 seq.) | 14.1% | +41.8% | 0.942 |
| botsort | cloudy | 4 | 0.837 | 0.885 | 21 (13.3) | 88.0% | 0.6% | +46.5% (148 vs 101, 3 seq.) | 48.5% | +70.3% | 0.928 |
| botsort | night | 3 | 0.944 | 0.969 | 3 (3.0) | 92.1% | 3.0% | +4.7% (89 vs 85, 3 seq.) | 7.1% | +4.0% | 0.977 |
| botsort | rainy | 3 | 0.772 | 0.870 | 29 (9.9) | 92.5% | 0.3% | +1.0% (193 vs 191, 2 seq.) | 3.1% | +25.2% | 0.896 |
| botsort | sunny | 7 | 0.733 | 0.875 | 12 (4.2) | 98.6% | 0.0% | +8.8% (247 vs 227, 7 seq.) | 10.6% | +56.5% | 0.955 |
| ocsort | all | 17 | 0.804 | 0.889 | 67 (8.0) | 93.7% | 0.6% | +11.8% (675 vs 604, 15 seq.) | 14.4% | +40.0% | 0.942 |
| ocsort | cloudy | 4 | 0.837 | 0.885 | 21 (13.3) | 88.0% | 0.6% | +47.5% (149 vs 101, 3 seq.) | 49.5% | +72.2% | 0.928 |
| ocsort | night | 3 | 0.946 | 0.970 | 3 (3.0) | 92.1% | 3.0% | +4.7% (89 vs 85, 3 seq.) | 7.1% | +4.0% | 0.977 |
| ocsort | rainy | 3 | 0.775 | 0.872 | 31 (10.5) | 92.5% | 0.3% | +0.5% (192 vs 191, 2 seq.) | 3.7% | +24.1% | 0.896 |
| ocsort | sunny | 7 | 0.734 | 0.875 | 12 (4.2) | 98.6% | 0.0% | +7.9% (245 vs 227, 7 seq.) | 10.6% | +51.2% | 0.955 |

*Whole frame: includes vehicles UA-DETRAC does not label (parked cars, far away, cut off at the edge), so it overstates the error; counting in the marked lanes is how the system counts.

## Per sequence (ByteTrack)

| Sequence | Weather | Camera | Frames | MOTA | IDF1 | ID sw. | Lanes | In lanes: annotated | Counted | Error | AP50 LTV | AP50 HTV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MVI_20012 | sunny | unstable | 936 | 0.644 | 0.841 | 1 | saved in GUI | 25 | 25 | +0.0% | 0.948 | 0.967 |
| MVI_20034 | sunny | unstable | 800 | 0.847 | 0.920 | 4 | saved in GUI | 16 | 16 | +0.0% | 0.959 | 0.965 |
| MVI_20035 | sunny | unstable | 800 | 0.870 | 0.935 | 5 | automatic (eval) | 63 | 75 | +19.0% | 0.971 | 0.000 |
| MVI_20061 | sunny | unstable | 800 | 0.823 | 0.903 | 3 | automatic (eval) | 46 | 48 | +4.3% | 0.969 | 0.927 |
| MVI_20062 | sunny | unstable | 800 | 0.313 | 0.740 | 1 | automatic (eval) | 27 | 34 | +25.9% | 0.944 | 0.940 |
| MVI_20063 | sunny | unstable | 800 | 0.614 | 0.816 | 9 | automatic (eval) | 21 | 26 | +23.8% | 0.954 | 0.884 |
| MVI_39051 | sunny | stable | 1120 | 0.817 | 0.915 | 1 | automatic (eval) | 29 | 30 | +3.4% | 0.992 | 0.972 |
| MVI_39501 | cloudy | stable | 540 | 0.337 | 0.731 | 1 | saved in GUI | 27 | 49 | +81.5% | 0.739 | 0.935 |
| MVI_39511 | cloudy | stable | 380 | 0.527 | 0.754 | 2 | automatic (eval) | 13 | 24 | +84.6% | 0.916 | 0.919 |
| MVI_39771 | night | stable | 570 | 0.895 | 0.948 | 0 | automatic (eval) | 23 | 24 | +4.3% | 0.957 | 0.995 |
| MVI_39861 | night | unstable | 745 | 0.824 | 0.891 | 2 | automatic (eval) | 4 | 4 | +0.0% | 0.925 | 0.995 |
| MVI_40701 | cloudy | stable | 1130 | 0.917 | 0.932 | 15 | automatic (eval) | 61 | 79 | +29.5% | 0.970 | 0.990 |
| MVI_40772 | night | stable | 1200 | 0.978 | 0.986 | 2 | automatic (eval) | 58 | 62 | +6.9% | 0.994 | 0.994 |
| MVI_40855 | cloudy | stable | 1090 | 0.908 | 0.905 | 6 | - | - | - | - | 0.959 | 0.995 |
| MVI_40903 | rainy | unstable | 1060 | 0.729 | 0.833 | 29 | - | - | - | - | 0.896 | 0.938 |
| MVI_63525 | rainy | stable | 985 | 0.900 | 0.942 | 6 | saved in GUI | 7 | 7 | +0.0% | 0.970 | 0.995 |
| MVI_63561 | rainy | unstable | 1285 | 0.845 | 0.923 | 17 | automatic (eval) | 184 | 191 | +3.8% | 0.951 | 0.624 |
