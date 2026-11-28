"""Evaluate the detect-then-classify pipeline against whole-image classification.

    python training/evaluate_pipeline.py --split test
    python training/evaluate_pipeline.py --split valid --tune   # grid-search aggregation settings

Two benchmarks:

1. Single-item photos: is the true ingredient found, and how many wrong ingredients
   are reported alongside it?
2. Multi-item scenes: 3 to 6 photos of different groceries pasted at random positions
   and sizes onto a plain background, scored by ingredient-level precision and recall.
   This is a synthetic stand-in for fridge or countertop photos, because the dataset
   only contains single-item images.

Detector outputs and crop predictions are cached in training/.cache, so re-running
with different aggregation settings takes seconds.
"""
import argparse
import hashlib
import itertools
import pickle
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pic2plate.classic.detector import FoodDetector  # noqa: E402
from pic2plate.classic.labels import CLASS_NAMES, to_ingredient  # noqa: E402
from pic2plate.classic.model import GroceryClassifier  # noqa: E402
from pic2plate.classic.pipeline import AggregationParams, _pad, aggregate, candidates  # noqa: E402

CACHE = ROOT / "training" / ".cache"
MAX_SIDE = 1024  # the web UI downsizes uploads to this


def load_split(split):
    d = ROOT / "dataset" / split
    data = pd.read_csv(d / "_classes.csv", skipinitialspace=True)
    items = []
    for _, row in data.iterrows():
        truth = [CLASS_NAMES[i] for i, v in enumerate(row.values[1:]) if int(v) == 1]
        if len(truth) == 1:
            items.append((d / row["filename"], to_ingredient(truth[0])))
    return items


def make_scene(rng, by_ing):
    """Paste 3-6 photos of distinct ingredients at random, mostly non-overlapping positions."""
    W, H = 1024, 768
    shade = rng.randint(200, 245)
    canvas = Image.new("RGB", (W, H), (shade, shade - rng.randint(0, 15), shade - rng.randint(5, 30)))
    ings = rng.sample(sorted(by_ing), rng.randint(3, 6))
    placed, truth = [], []
    for ing in ings:
        for _ in range(50):
            s = rng.randint(200, 360)
            x, y = rng.randint(0, W - s), rng.randint(0, H - s)
            box = (x, y, x + s, y + s)
            if all(_overlap(box, b) < 0.15 for b in placed):
                break
        else:
            continue
        canvas.paste(Image.open(rng.choice(by_ing[ing])).convert("RGB").resize((s, s)), (x, y))
        placed.append(box)
        truth.append(ing)
    return canvas, truth


def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def shrink(im):
    s = min(1, MAX_SIDE / max(im.size))
    return im.resize((round(im.width * s), round(im.height * s))) if s < 1 else im


def build(split, n_single, n_scenes, seed, weights):
    """Run the detector and classifier once per image and cache the raw outputs."""
    CACHE.mkdir(exist_ok=True)
    tag = hashlib.md5(Path(weights).read_bytes()[:1 << 20]).hexdigest()[:8]
    key = CACHE / f"{split}-{n_single}-{n_scenes}-{seed}-{tag}.pkl"
    if key.exists():
        return pickle.loads(key.read_bytes())

    rng = random.Random(seed)
    items = load_split(split)
    singles = rng.sample(items, min(n_single, len(items)))
    by_ing = {}
    for path, ing in items:
        by_ing.setdefault(ing, []).append(path)

    det_key = CACHE / f"det-{split}-{n_single}-{n_scenes}-{seed}.pkl"
    detector = None if det_key.exists() else FoodDetector()
    det_cache = pickle.loads(det_key.read_bytes()) if det_key.exists() else {}
    clf = GroceryClassifier(weights)

    def run(name, im, truth):
        im = shrink(im.convert("RGB"))
        if name not in det_cache:
            det_cache[name] = detector.detect(im)
        cands = candidates(det_cache[name])
        preds = clf.predict_batch([im] + [im.crop(_pad(c["box"], *im.size)) for c in cands])
        return {"size": im.size, "cands": cands, "whole": preds[0], "crops": preds[1:], "truth": truth}

    data = {"single": [], "scenes": []}
    for i, (path, ing) in enumerate(singles):
        data["single"].append(run(f"s{i}", Image.open(path), [ing]))
    for i in range(n_scenes):
        im, truth = make_scene(rng, by_ing)
        data["scenes"].append(run(f"m{i}", im, truth))
        print(f"\r  scenes {i + 1}/{n_scenes}", end="", file=sys.stderr)
    print(file=sys.stderr)

    det_key.write_bytes(pickle.dumps(det_cache))
    key.write_bytes(pickle.dumps(data))
    return data


def evaluate(data, params):
    def whole_only(r):
        top = r["whole"][0]
        return {top["ingredient"]} if top["confident"] else set()

    def pipeline(r):
        out = aggregate(r["size"], r["cands"], r["crops"], r["whole"], params)
        return {i["ingredient"] for i in out["ingredients"]}

    res = {}
    for name, fn in (("whole-image only", whole_only), ("detect + classify", pipeline)):
        hit = extra = 0
        for r in data["single"]:
            found = fn(r)
            hit += r["truth"][0] in found
            extra += len(found - set(r["truth"]))
        tp = fp = fn_ = 0
        for r in data["scenes"]:
            found, truth = fn(r), set(r["truth"])
            tp, fp, fn_ = tp + len(found & truth), fp + len(found - truth), fn_ + len(truth - found)
        rec, prec = tp / max(1, tp + fn_), tp / max(1, tp + fp)
        res[name] = {
            "single_hit": hit / len(data["single"]), "single_extra": extra / len(data["single"]),
            "recall": rec, "precision": prec, "f1": 2 * rec * prec / max(1e-9, rec + prec),
        }
    return res


def report(res, n_single, n_scenes):
    print(f"{'':20s}{'single: found':>15s}{'wrong extras':>14s}{'scenes: recall':>16s}{'precision':>11s}{'F1':>7s}")
    for name, r in res.items():
        print(f"{name:20s}{r['single_hit']:>15.1%}{r['single_extra']:>14.2f}"
              f"{r['recall']:>16.1%}{r['precision']:>11.1%}{r['f1']:>7.2f}")
    print(f"({n_single} single-item photos, {n_scenes} scenes of 3-6 items)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--single", type=int, default=200)
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default=ROOT / "models" / "pic2plate_resnet18.pth")
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()

    data = build(args.split, args.single, args.scenes, args.seed, args.weights)

    if args.tune:
        grid = itertools.product([0.4, 0.5, 0.6, 0.7, 0.8], [0.85, 0.9, 0.95, 0.98, 1.01],
                                 [2, 3, 99], [0.5, 0.6, 0.8])
        scored = []
        for bt, st, ms, wt in grid:
            if st < bt:
                continue
            p = AggregationParams(box_threshold=bt, strong_threshold=st, min_support=ms, whole_threshold=wt)
            r = evaluate(data, p)["detect + classify"]
            # Favour scene F1, but don't buy it with a worse single-item experience.
            score = r["f1"] - 0.25 * r["single_extra"] - 0.5 * max(0, 0.93 - r["single_hit"])
            scored.append((score, p, r))
        scored.sort(key=lambda x: -x[0])
        for score, p, r in scored[:8]:
            print(f"{score:.3f}  {p}  scene F1 {r['f1']:.2f} (R {r['recall']:.0%} P {r['precision']:.0%})"
                  f"  single {r['single_hit']:.1%} extras {r['single_extra']:.2f}")
        return

    report(evaluate(data, AggregationParams()), len(data["single"]), len(data["scenes"]))


if __name__ == "__main__":
    main()
