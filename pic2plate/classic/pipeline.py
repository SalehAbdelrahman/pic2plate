"""Two-stage vision pipeline: detect objects, then identify each one.

    photo ─► FoodDetector ─┬─ COCO detections ─┐
                           └─ RPN proposals ───┴─► crop ─► GroceryClassifier ─┐
      └──────────────────────────────────────────► GroceryClassifier (whole) ─┴─► aggregate

Aggregation turns many noisy per-box guesses into one ingredient list:

* a box counts as *identified* if the classifier is at least ``box_threshold`` sure,
  or, failing that, if the detector confidently called it a COCO food (e.g. broccoli);
* an ingredient is reported if one box is very sure (``strong_threshold``) or at
  least ``min_support`` boxes agree on it, which filters out one-off misreads;
* the whole-photo guess is added for close-ups, where the item fills the frame and
  no box isolates it.
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from .detector import COCO_FOODS, FoodDetector
from .model import GroceryClassifier


@dataclass
class AggregationParams:
    # Defaults are the best setting from a grid search on the validation split
    # (training/evaluate_pipeline.py --split valid --tune). Requiring two agreeing
    # boxes (min_support) never helped: misreads repeat across overlapping boxes.
    box_threshold: float = 0.4
    strong_threshold: float = 0.98
    min_support: int = 99
    whole_threshold: float = 0.8
    coco_threshold: float = 0.5


def _pad(box, w, h, frac=0.08):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * frac, (y2 - y1) * frac
    return (max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy))


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _covered(small, big, frac=0.7):
    """True if at least ``frac`` of ``small``'s area lies inside ``big``."""
    ix = max(0, min(small[2], big[2]) - max(small[0], big[0]))
    iy = max(0, min(small[3], big[3]) - max(small[1], big[1]))
    area = (small[2] - small[0]) * (small[3] - small[1])
    return area > 0 and ix * iy / area >= frac


def candidates(found: dict) -> list[dict]:
    """Merge detector output into one candidate list; proposals duplicating a detection are dropped."""
    cands = [{"box": d["box"], "kind": "detection", "det_label": d["label"], "det_score": d["score"]}
             for d in found["detections"]]
    for p in found["proposals"]:
        if all(_iou(p["box"], c["box"]) < 0.7 for c in cands):
            cands.append({"box": p["box"], "kind": "proposal", "det_label": None, "det_score": p["score"]})
    return cands


def aggregate(size, cands, crop_preds, whole, params: AggregationParams) -> dict:
    w, h = size
    objects = []
    for c, preds in zip(cands, crop_preds):
        top = preds[0]
        obj = {"box": c["box"], "kind": c["kind"], "detector": {"label": c["det_label"], "score": c["det_score"]},
               "guess": top, "ingredient": None, "label": None, "confidence": top["confidence"], "source": None}
        if top["confidence"] >= params.box_threshold:
            obj.update(ingredient=top["ingredient"], label=top["label"], source="classifier")
        elif c["det_label"] in COCO_FOODS and c["det_score"] >= params.coco_threshold:
            obj.update(ingredient=COCO_FOODS[c["det_label"]], label=c["det_label"],
                       confidence=c["det_score"], source="detector")
        objects.append(obj)

    # Ingredient-level voting.
    support: dict[str, list[dict]] = {}
    for o in objects:
        if o["ingredient"]:
            support.setdefault(o["ingredient"], []).append(o)
    accepted = {
        ing for ing, objs in support.items()
        if max(o["confidence"] for o in objs) >= params.strong_threshold
        or len(objs) >= params.min_support
        or any(o["source"] == "detector" for o in objs)
    }

    # Boxes to show: accepted ones, largest first, skipping boxes mostly inside a bigger
    # box of the same ingredient (so a pile of carrots is one box, not twelve), plus
    # COCO detections we couldn't identify.
    shown = []
    for o in sorted(objects, key=lambda o: -(o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1])):
        if o["ingredient"] in accepted:
            if not any(s["ingredient"] == o["ingredient"] and _covered(o["box"], s["box"]) for s in shown):
                shown.append(o)
        elif o["kind"] == "detection" and not any(_covered(o["box"], s["box"]) for s in shown):
            shown.append({**o, "ingredient": None, "label": None, "source": None})

    found: dict[str, dict] = {}
    for o in objects:
        if o["ingredient"] in accepted:
            e = found.setdefault(o["ingredient"], {"ingredient": o["ingredient"], "label": o["label"],
                                                   "confidence": 0.0, "count": 0})
            if o["confidence"] > e["confidence"]:
                e.update(label=o["label"], confidence=o["confidence"])
    for s in shown:
        if s["ingredient"]:
            found[s["ingredient"]]["count"] += 1

    top = whole[0]
    if top["confident"] and (top["confidence"] >= params.whole_threshold or not found):
        e = found.setdefault(top["ingredient"], {"ingredient": top["ingredient"], "label": top["label"],
                                                 "confidence": 0.0, "count": 0})
        if top["confidence"] > e["confidence"]:
            e.update(label=top["label"], confidence=top["confidence"])

    for o in shown:
        x1, y1, x2, y2 = o["box"]
        o["box"] = [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)]
        o["confidence"] = round(o["confidence"], 4)
    return {
        "size": [w, h],
        "objects": shown,
        "whole_image": whole,
        "ingredients": sorted(found.values(), key=lambda e: -e["confidence"]),
    }


class VisionPipeline:
    def __init__(self, classifier: GroceryClassifier, detector: FoodDetector | None,
                 params: AggregationParams | None = None):
        self.classifier = classifier
        self.detector = detector
        self.params = params or AggregationParams()

    def analyze(self, image: Image.Image) -> dict:
        image = image.convert("RGB")
        w, h = image.size
        found = self.detector.detect(image) if self.detector else {"detections": [], "proposals": []}
        cands = candidates(found)
        preds = self.classifier.predict_batch([image] + [image.crop(_pad(c["box"], w, h)) for c in cands])
        return aggregate((w, h), cands, preds[1:], preds[0], self.params)
