# Wrong-way detection - evaluation

19 UA-DETRAC videos (15 held out, 12.5 min), each played forward (normal traffic: false alarms) and reversed (every moving vehicle drives against its lane: recall).
Thresholds chosen on the 4 seen videos: min travel **1.5** box heights, min time **0.5 s** (window 1.0 s, min speed 0.3 box heights/s).

| Setting | Group | True wrong-way (reversed) | Precision (annotated only) | Recall | F1 | Median delay (s) | False alarms forward (per hour) |
|---|---|---|---|---|---|---|---|
| Annotated boxes and ids (perfect tracker) | held-out | 555 | 1.000 (1.000) | 0.939 | 0.968 | 0.68 | 1 (6.98) |
| Annotated boxes and ids (perfect tracker) | seen | 298 | 0.997 (0.997) | 0.987 | 0.992 | 0.64 | 0 (0.0) |
| Annotated boxes and ids (perfect tracker) | all | 853 | 0.999 (0.999) | 0.955 | 0.977 | 0.64 | 1 (4.79) |
| YOLO + BoT-SORT | held-out | 555 | 0.977 (0.994) | 0.932 | 0.954 | 0.72 | 1 (6.98) |
| YOLO + BoT-SORT | seen | 298 | 1.000 (1.000) | 0.990 | 0.995 | 0.64 | 0 (0.0) |
| YOLO + BoT-SORT | all | 853 | 0.985 (0.996) | 0.952 | 0.968 | 0.68 | 1 (4.79) |
| YOLO + ByteTrack | held-out | 555 | 0.977 (0.994) | 0.932 | 0.954 | 0.72 | 1 (6.98) |
| YOLO + ByteTrack | seen | 298 | 1.000 (1.000) | 0.990 | 0.995 | 0.64 | 0 (0.0) |
| YOLO + ByteTrack | all | 853 | 0.985 (0.996) | 0.952 | 0.968 | 0.68 | 1 (4.79) |
| YOLO + OC-SORT | held-out | 555 | 0.977 (0.994) | 0.932 | 0.954 | 0.72 | 1 (6.98) |
| YOLO + OC-SORT | seen | 298 | 1.000 (1.000) | 0.990 | 0.995 | 0.64 | 0 (0.0) |
| YOLO + OC-SORT | all | 853 | 0.985 (0.996) | 0.952 | 0.968 | 0.68 | 1 (4.79) |
| Pixels instead of box heights | held-out | 555 | 0.941 (0.972) | 0.950 | 0.945 | 0.64 | 5 (34.91) |
| Pixels instead of box heights | seen | 298 | 1.000 (1.000) | 0.997 | 0.998 | 0.64 | 0 (0.0) |
| Pixels instead of box heights | all | 853 | 0.961 (0.982) | 0.966 | 0.964 | 0.64 | 5 (23.93) |
| End-to-end displacement, no jump check | held-out | 555 | 0.979 (0.994) | 0.933 | 0.956 | 0.72 | 1 (6.98) |
| End-to-end displacement, no jump check | seen | 298 | 1.000 (1.000) | 0.990 | 0.995 | 0.64 | 0 (0.0) |
| End-to-end displacement, no jump check | all | 853 | 0.987 (0.996) | 0.953 | 0.970 | 0.68 | 1 (4.79) |

Direction learning (YOLO + BoT-SORT, forward clips): {'lanes_with_traffic': 76, 'learned': 52, 'learned_correct': 52, 'median_time_to_learn_s': 15.1, 'lanes_with_config_direction': 57, 'config_direction_correct': 55}

