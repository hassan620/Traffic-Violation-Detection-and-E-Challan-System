"""wld: vehicle-type-based wrong-lane detection.

Modules
-------
classes   project classes (Bike, LTV, HTV) and label mappings from each dataset
dataio    YOLO label reading/writing and file-name helpers
lanes     lane polygons + per-lane rules loaded from a JSON config
rules     tracking-free per-lane dwell timer that raises violations
detector  YOLO wrapper that returns detections in project classes
engine    video loop: detect -> assign lane -> check rule -> draw/log/alarm
metrics   detection metrics (AP, confusion matrix) and violation-event matching
alarm     non-blocking alarm sound
hardware  GPU/CPU detection and training-setting recommendations
"""

__version__ = "1.0.0"
