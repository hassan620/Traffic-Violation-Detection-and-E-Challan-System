"""Project classes and how every data source's labels map onto them.

Edit the dictionaries below if your labelling uses different names.
"""
from __future__ import annotations

CLASSES = ["Bike", "LTV", "HTV"]
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}

# UA-DETRAC `vehicle_type` attribute -> project class
UADETRAC_MAP = {"car": "LTV", "van": "LTV", "bus": "HTV", "others": "HTV"}

# MIO-TCD localization labels -> project class.
# bicycle, pedestrian and non_motorized_vehicle are not target classes: their
# boxes are dropped and the image is kept.
MIOTCD_MAP = {
    "motorcycle": "Bike",
    "car": "LTV",
    "pickup_truck": "LTV",
    "work_van": "LTV",
    "bus": "HTV",
    "articulated_truck": "HTV",
    "single_unit_truck": "HTV",
}
# "motorized_vehicle" = a vehicle too small/occluded to name. It cannot be
# mapped, and leaving it unlabelled would teach the model it is background,
# so images that contain one are skipped.
MIOTCD_SKIP_IMAGE = {"motorized_vehicle"}

# COCO (pretrained baseline model) -> project class.
# COCO has no pickup/van class: pickups usually come out as "truck" -> HTV,
# which is exactly the error fine-tuning is meant to fix.
COCO_MAP = {"motorcycle": "Bike", "car": "LTV", "bus": "HTV", "truck": "HTV"}

# Names a labelling tool export might use for the project classes.
OWN_NAME_MAP = {
    "bike": "Bike", "motorbike": "Bike", "motorcycle": "Bike", "scooter": "Bike",
    "ltv": "LTV", "car": "LTV", "jeep": "LTV", "suv": "LTV", "van": "LTV",
    "pickup": "LTV", "pickup_truck": "LTV",
    "htv": "HTV", "bus": "HTV", "truck": "HTV", "lorry": "HTV",
    "trailer": "HTV", "tanker": "HTV",
}


def normalise(name: str) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def map_name(name: str, mapping: dict) -> str | None:
    """Map a source label to a project class name, or None to drop it."""
    key = normalise(name)
    if key in {c.lower() for c in CLASSES}:
        return next(c for c in CLASSES if c.lower() == key)
    return mapping.get(key)


def model_class_lookup(names: dict) -> dict:
    """Model class id -> project class, for a fine-tuned or a COCO model.

    A fine-tuned model already predicts Bike/LTV/HTV; a COCO model is mapped
    through COCO_MAP. Classes that map to nothing are ignored at inference.
    """
    names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else dict(names)
    project = {c.lower(): c for c in CLASSES}
    lookup = {i: project[normalise(n)] for i, n in names.items() if normalise(n) in project}
    if lookup:
        return lookup
    return {i: COCO_MAP[normalise(n)] for i, n in names.items() if normalise(n) in COCO_MAP}
