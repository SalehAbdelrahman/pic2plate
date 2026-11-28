"""Loads the fine-tuned ResNet-18 grocery classifier and runs inference."""
from __future__ import annotations

import threading
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18

from .labels import CLASS_NAMES, to_ingredient

# Must match the preprocessing used in training/train.py (no normalisation).
_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


class GroceryClassifier:
    def __init__(self, weights_path: str | Path, threshold: float = 0.3):
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()
        self._lock = threading.Lock()

    @torch.inference_mode()
    def predict_batch(self, images: list[Image.Image], top_k: int = 3) -> list[list[dict]]:
        """Classify several images (e.g. crops from the detector) in one forward pass.

        For each image, returns its most likely classes, best first. Every class above
        the threshold is included; if none clear it, the single best guess is returned
        with ``confident: False`` so callers can decide what to do with it.
        """
        if not images:
            return []
        batch = torch.stack([_TRANSFORM(im.convert("RGB")) for im in images]).to(self.device)
        with self._lock:
            probs = torch.sigmoid(self.model(batch)).cpu()
        scores, indices = probs.topk(top_k, dim=1)

        out = []
        for row_scores, row_idx in zip(scores.tolist(), indices.tolist()):
            preds = []
            for rank, (score, idx) in enumerate(zip(row_scores, row_idx)):
                if rank > 0 and score < self.threshold:
                    break
                label = CLASS_NAMES[idx]
                preds.append({
                    "label": label,
                    "ingredient": to_ingredient(label),
                    "confidence": round(score, 4),
                    "confident": score >= self.threshold,
                })
            out.append(preds)
        return out

    def predict(self, image: Image.Image, top_k: int = 3) -> list[dict]:
        return self.predict_batch([image], top_k)[0]
