"""Stage 2 of the hybrid pipeline: find each named item in the photo.

OWLv2 (google/owlv2-base-patch16-ensemble) is an open-vocabulary detector: given text
queries such as "egg carton" or "bunch of bananas", it returns boxes for them, so it
isn't limited to a fixed list of classes.

The image and the text queries are encoded separately. The expensive image pass can
run while the VLM is still deciding what is in the photo, and the cheap text pass
runs once its answer arrives.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import torch
from PIL import Image
from torchvision.ops import batched_nms, box_iou
from transformers import Owlv2ForObjectDetection, Owlv2Processor

MODEL_ID = "google/owlv2-base-patch16-ensemble"


def _inside(small: torch.Tensor, big: torch.Tensor, frac: float = 0.7) -> bool:
    """True if at least ``frac`` of ``small``'s area lies inside ``big``."""
    ix = (torch.minimum(small[2], big[2]) - torch.maximum(small[0], big[0])).clamp(min=0)
    iy = (torch.minimum(small[3], big[3]) - torch.maximum(small[1], big[1])).clamp(min=0)
    area = (small[2] - small[0]) * (small[3] - small[1])
    return bool(area > 0 and ix * iy / area >= frac)


@dataclass
class ImageEncoding:
    size: tuple[int, int]          # original (width, height)
    image_feats: torch.Tensor      # [1, patches, dim]
    boxes: torch.Tensor            # [patches, 4] in original pixel coordinates (x1, y1, x2, y2)


class OpenVocabDetector:
    def __init__(self, model_id: str = MODEL_ID):
        # Downloaded (~620 MB) to the Hugging Face cache on first use.
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).eval()
        self._lock = threading.Lock()

    @torch.inference_mode()
    def encode_image(self, image: Image.Image) -> ImageEncoding:
        image = image.convert("RGB")
        w, h = image.size
        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"]
        with self._lock:
            feature_map, _ = self.model.image_embedder(pixel_values=pixel_values)
            b, ph, pw, dim = feature_map.shape
            image_feats = feature_map.reshape(b, ph * pw, dim)
            pred = self.model.box_predictor(image_feats, feature_map)[0]  # [patches, 4] cx, cy, w, h in [0, 1]
        # OWLv2 pads the image to a square at the bottom/right, so boxes are relative to that square.
        side = max(w, h)
        cx, cy, bw, bh = pred.unbind(-1)
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1) * side
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        return ImageEncoding(size=(w, h), image_feats=image_feats, boxes=boxes)

    @torch.inference_mode()
    def detect(self, enc: ImageEncoding, queries: list[str], threshold: float = 0.2,
               relative: float = 0.5, max_per_query: int = 8, nms_iou: float = 0.3) -> list[dict]:
        """Boxes for each query: ``{"box": [x1, y1, x2, y2], "query": i, "score": s}``.

        A box is kept if its score clears ``threshold`` and is at least ``relative`` times
        the best score for the same query (OWLv2 scores are poorly calibrated across
        queries, so a per-query relative cut is more reliable than one global threshold).
        """
        if not queries:
            return []
        text = self.processor(text=[f"a photo of {q}" for q in queries], return_tensors="pt")
        with self._lock:
            query_embeds = self.model.owlv2.get_text_features(
                input_ids=text["input_ids"], attention_mask=text["attention_mask"])
            if not isinstance(query_embeds, torch.Tensor):  # some versions return an output object
                query_embeds = query_embeds.pooler_output
            logits, _ = self.model.class_predictor(enc.image_feats, query_embeds[None])
        scores = torch.sigmoid(logits[0])  # [patches, queries]

        best, labels = scores.max(-1)       # each patch's best query
        keep = torch.zeros_like(best, dtype=torch.bool)
        for q in range(len(queries)):
            mask = labels == q
            if mask.any():
                top = best[mask].max()
                keep |= mask & (best >= threshold) & (best >= relative * top)
        if not keep.any():
            return []
        boxes, best, labels = enc.boxes[keep], best[keep], labels[keep]

        order = batched_nms(boxes, best, labels, nms_iou)
        # Across queries: one physical object shouldn't be claimed by two items.
        kept = []
        for i in order.tolist():
            if all(box_iou(boxes[i:i + 1], boxes[j:j + 1]).item() < 0.7 for j in kept):
                kept.append(i)
        # Within a query, show a pile as one box: largest first, dropping boxes that sit
        # mostly inside a bigger box for the same item.
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        merged = []
        for i in sorted(kept, key=lambda k: -float(area[k])):
            if not any(labels[j] == labels[i] and _inside(boxes[i], boxes[j]) for j in merged):
                merged.append(i)
        kept = sorted(merged, key=lambda k: -float(best[k]))
        per_query: dict[int, int] = {}
        out = []
        for i in kept:
            q = int(labels[i])
            if per_query.get(q, 0) >= max_per_query:
                continue
            per_query[q] = per_query.get(q, 0) + 1
            out.append({"box": [round(v, 1) for v in boxes[i].tolist()], "query": q,
                        "score": round(float(best[i]), 4)})
        return out
