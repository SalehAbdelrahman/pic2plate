"""Object detection stage: find candidate food items in a photo.

Uses torchvision's Faster R-CNN (MobileNetV3-Large FPN backbone) pretrained on COCO and
takes two kinds of boxes from a single forward pass:

* **Detections**: the model's final COCO-labelled boxes. Reliable, but COCO only has
  a handful of foods, so most groceries (avocados, onions, cartons) are never found.
* **Proposals**: the Region Proposal Network's class-agnostic "there is an object
  here" boxes, ranked by objectness. These cover the items COCO has no class for.

Both are passed to the grocery classifier, which decides what each box contains.
"""
from __future__ import annotations

import threading

import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.rpn import concat_box_prediction_layers
from torchvision.ops import box_area, nms
from torchvision.transforms.functional import to_tensor

_WEIGHTS = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
_CATEGORIES = _WEIGHTS.meta["categories"]

# COCO classes that are never groceries. Anything else (bottle, cup, bowl, "book",
# which is how cartons usually get labelled, the COCO foods, ...) is kept as a candidate.
_NOT_FOOD = {
    "__background__", "N/A", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "clock", "scissors", "teddy bear",
    "hair drier", "toothbrush", "knife", "fork", "spoon",
}

# COCO foods we can name directly when the grocery classifier isn't sure.
COCO_FOODS = {"banana": "banana", "apple": "apple", "orange": "orange",
              "broccoli": "broccoli", "carrot": "carrot"}


class FoodDetector:
    def __init__(self, score_threshold: float = 0.25, max_detections: int = 30,
                 max_proposals: int = 40, nms_iou: float = 0.5,
                 min_area: float = 0.005, max_area: float = 0.9):
        self.score_threshold = score_threshold
        self.max_detections = max_detections
        self.max_proposals = max_proposals
        self.nms_iou = nms_iou
        self.min_area = min_area      # fraction of the image; smaller boxes are noise
        self.max_area = max_area      # bigger boxes are "the whole photo", handled separately
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Weights are downloaded (~74 MB) to the torch cache on first use.
        self.model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=_WEIGHTS, box_score_thresh=score_threshold,
        ).to(self.device).eval()
        self._lock = threading.Lock()

    def _filter(self, boxes, scores, w, h, limit):
        area = box_area(boxes) / (w * h)
        keep = (area >= self.min_area) & (area <= self.max_area)
        boxes, scores = boxes[keep], scores[keep]
        order = nms(boxes, scores, self.nms_iou)[:limit]
        return order, boxes, scores

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> dict:
        """Return ``{"detections": [...], "proposals": [...]}``.

        Each box is a dict with pixel ``box`` [x1, y1, x2, y2] and ``score``;
        detections also carry their COCO ``label``.
        """
        image = image.convert("RGB")
        w, h = image.size
        m = self.model
        with self._lock:
            images, _ = m.transform([to_tensor(image).to(self.device)])
            features = m.backbone(images.tensors)
            feats = list(features.values())

            # Region proposals with their objectness scores (torchvision's rpn.forward
            # only returns the boxes, so this reproduces its inference path).
            objectness, deltas = m.rpn.head(feats)
            anchors = m.rpn.anchor_generator(images, feats)
            per_level = [o[0].shape[0] * o[0].shape[1] * o[0].shape[2] for o in objectness]
            objectness, deltas = concat_box_prediction_layers(objectness, deltas)
            proposals = m.rpn.box_coder.decode(deltas, anchors).view(1, -1, 4)
            rpn_boxes, rpn_scores = m.rpn.filter_proposals(
                proposals, objectness, images.image_sizes, per_level)

            # Final COCO detections from the same proposals.
            dets, _ = m.roi_heads(features, rpn_boxes, images.image_sizes)
            dets = m.transform.postprocess(dets, images.image_sizes, [(h, w)])[0]

        # Proposals are in the resized image's coordinates.
        rh, rw = images.image_sizes[0]
        scale = torch.tensor([w / rw, h / rh, w / rw, h / rh], device=rpn_boxes[0].device)
        p_order, p_boxes, p_scores = self._filter(
            rpn_boxes[0] * scale, rpn_scores[0], w, h, self.max_proposals)

        food = torch.tensor([_CATEGORIES[l] not in _NOT_FOOD for l in dets["labels"].tolist()],
                            dtype=torch.bool)
        d_boxes, d_scores, d_labels = dets["boxes"][food], dets["scores"][food], dets["labels"][food]
        d_order, d_boxes, d_scores = self._filter(d_boxes, d_scores, w, h, self.max_detections)
        area = box_area(dets["boxes"][food]) / (w * h)
        d_labels = d_labels[(area >= self.min_area) & (area <= self.max_area)]

        def pack(boxes, scores, order, labels=None):
            return [
                {"box": [round(v, 1) for v in boxes[i].tolist()],
                 "score": round(float(scores[i]), 4),
                 **({"label": _CATEGORIES[labels[i]]} if labels is not None else {})}
                for i in order.tolist()
            ]

        return {
            "detections": pack(d_boxes.cpu(), d_scores.cpu(), d_order.cpu(), d_labels.cpu()),
            "proposals": pack(p_boxes.cpu(), p_scores.cpu(), p_order.cpu()),
        }
