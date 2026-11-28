"""The hybrid vision pipeline: a VLM decides *what* is in the photo, OWLv2 finds *where*.

    photo ─┬─► Claude (structured output) ─► items + visual queries ─┐
           └─► OWLv2 image encoder (runs at the same time) ─────────┴─► boxes per item

Without an ANTHROPIC_API_KEY it runs in local mode: OWLv2 alone, prompted with a
built-in vocabulary of common foods. That works offline and costs nothing, but it can't
read package labels and only finds what's in the vocabulary.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from .grounding import OpenVocabDetector
from .vlm import FoodIdentifier, VisionError  # noqa: F401  (re-exported for the app)

# Local-mode vocabulary: (detector query, ingredient name).
LOCAL_VOCABULARY = [
    ("apple", "apple"), ("banana", "banana"), ("orange", "orange"), ("lemon", "lemon"),
    ("lime", "lime"), ("grapes", "grapes"), ("strawberries", "strawberries"),
    ("blueberries", "blueberries"), ("pear", "pear"), ("peach", "peach"), ("mango", "mango"),
    ("pineapple", "pineapple"), ("watermelon", "watermelon"), ("avocado", "avocado"),
    ("kiwi fruit", "kiwi"), ("tomato", "tomato"), ("potato", "potato"), ("sweet potato", "sweet potato"),
    ("onion", "onion"), ("garlic bulb", "garlic"), ("carrot", "carrot"), ("broccoli", "broccoli"),
    ("cauliflower", "cauliflower"), ("cabbage", "cabbage"), ("lettuce", "lettuce"),
    ("spinach leaves", "spinach"), ("cucumber", "cucumber"), ("zucchini", "zucchini"),
    ("eggplant", "eggplant"), ("bell pepper", "bell pepper"), ("chili pepper", "chili pepper"),
    ("mushrooms", "mushroom"), ("corn on the cob", "corn"), ("green beans", "green beans"),
    ("asparagus", "asparagus"), ("celery", "celery"), ("leek", "leek"), ("ginger root", "ginger"),
    ("fresh herbs", "herbs"), ("raw chicken", "chicken"), ("raw beef", "beef"),
    ("ground meat", "ground beef"), ("bacon", "bacon"), ("sausages", "sausage"),
    ("raw fish fillet", "fish"), ("shrimp", "shrimp"), ("eggs", "eggs"), ("egg carton", "eggs"),
    ("milk carton", "milk"), ("milk bottle", "milk"), ("block of cheese", "cheese"),
    ("yogurt cup", "yogurt"), ("butter", "butter"), ("tofu", "tofu"), ("bread loaf", "bread"),
    ("tortillas", "tortillas"), ("pasta", "pasta"), ("rice bag", "rice"), ("can of beans", "beans"),
    ("canned tomatoes", "canned tomatoes"), ("jar of sauce", "pasta sauce"),
]


def _norm_box(box, w, h):
    x1, y1, x2, y2 = box
    return [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)]


class HybridPipeline:
    def __init__(self, detector: OpenVocabDetector, identifier: FoodIdentifier | None):
        self.detector = detector
        self.identifier = identifier
        self.mode = "hybrid" if identifier else "local"
        self._pool = ThreadPoolExecutor(max_workers=4)

    def analyze(self, image: Image.Image) -> dict:
        image = image.convert("RGB")
        w, h = image.size
        if self.identifier is None:
            return self._analyze_local(image)

        # Start the slow image encoding while the VLM call is in flight.
        enc_future = self._pool.submit(self.detector.encode_image, image)
        items = self.identifier.identify(image)
        enc = enc_future.result()

        # Claude has already said these items are in the photo, so a lower bar than local
        # mode is fine; the per-query relative cut keeps the weaker duplicates out.
        dets = self.detector.detect(enc, [it.visual_query for it in items], threshold=0.2, relative=0.55)
        objects, counts = [], [0] * len(items)
        for d in dets:
            it = items[d["query"]]
            counts[d["query"]] += 1
            objects.append({
                "box": _norm_box(d["box"], w, h), "ingredient": it.name, "detail": it.detail,
                "query": it.visual_query, "confidence": d["score"], "source": "owlv2",
            })

        ingredients = {}
        for it, n in zip(items, counts):
            e = ingredients.get(it.name)
            if e:  # the VLM listed two variants under one name: merge them
                e["detail"] += f"; {it.detail}"
                e["boxes"] += n
                continue
            ingredients[it.name] = {
                "ingredient": it.name, "detail": it.detail, "category": it.category,
                "quantity": it.quantity, "certainty": it.certainty, "boxes": n,
            }
        return {"mode": self.mode, "model": self.identifier.model, "size": [w, h],
                "objects": objects, "ingredients": list(ingredients.values())}

    def _analyze_local(self, image: Image.Image) -> dict:
        w, h = image.size
        enc = self.detector.encode_image(image)
        queries = [q for q, _ in LOCAL_VOCABULARY]
        dets = self.detector.detect(enc, queries, threshold=0.3, relative=0.6)
        objects, ingredients = [], {}
        for d in dets:
            query, name = LOCAL_VOCABULARY[d["query"]]
            objects.append({"box": _norm_box(d["box"], w, h), "ingredient": name, "detail": query,
                            "query": query, "confidence": d["score"], "source": "owlv2"})
            e = ingredients.setdefault(name, {"ingredient": name, "detail": "", "category": None,
                                              "quantity": "", "certainty": None, "boxes": 0,
                                              "confidence": 0.0})
            e["boxes"] += 1
            e["confidence"] = max(e["confidence"], d["score"])
        return {"mode": self.mode, "model": None, "size": [w, h], "objects": objects,
                "ingredients": sorted(ingredients.values(), key=lambda e: -e["confidence"])}


def build_pipeline() -> HybridPipeline:
    """Hybrid mode if ANTHROPIC_API_KEY is set (e.g. in .env), local OWLv2-only mode otherwise."""
    key = os.getenv("ANTHROPIC_API_KEY")
    return HybridPipeline(OpenVocabDetector(), FoodIdentifier(api_key=key) if key else None)
