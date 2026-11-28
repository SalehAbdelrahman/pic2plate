"""Run a vision pipeline on a photo and save it with the detections drawn on.

    python scripts/annotate.py photo.jpg out.jpg                 # hybrid (or local fallback)
    python scripts/annotate.py photo.jpg out.jpg --pipeline classic

Used to produce the comparison images in docs/.
"""
import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

PALETTE = [(63, 191, 115), (240, 138, 42), (66, 133, 244), (229, 138, 156), (155, 89, 182),
           (26, 188, 156), (241, 196, 15), (231, 76, 60), (52, 73, 94), (46, 204, 113)]


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(image: Image.Image, result: dict, title: str = "") -> Image.Image:
    """Draw ``result["objects"]`` (normalised boxes) and an ingredient legend under the photo."""
    image = image.convert("RGB")
    w, h = image.size
    scale = max(1, round(max(w, h) / 640))
    font, small = _font(12 * scale), _font(11 * scale)
    colors = {}
    canvas = image.copy()
    d = ImageDraw.Draw(canvas)
    for obj in result["objects"]:
        x1, y1, x2, y2 = obj["box"][0] * w, obj["box"][1] * h, obj["box"][2] * w, obj["box"][3] * h
        name = obj.get("ingredient")
        if name is None:
            d.rectangle((x1, y1, x2, y2), outline=(200, 200, 200), width=scale)
            continue
        color = colors.setdefault(name, PALETTE[len(colors) % len(PALETTE)])
        d.rectangle((x1, y1, x2, y2), outline=color, width=2 * scale)
        label = f"{name} {obj['confidence']:.2f}" if isinstance(obj.get("confidence"), float) else name
        tw = d.textlength(label, font=small)
        d.rectangle((x1, y1, x1 + tw + 6 * scale, y1 + 14 * scale), fill=color)
        d.text((x1 + 3 * scale, y1 + 1 * scale), label, fill=(15, 25, 20), font=small)

    names = [i["ingredient"] for i in result["ingredients"]]
    lines = [title] if title else []
    lines.append("Found: " + (", ".join(names) if names else "nothing"))
    line_h = 18 * scale
    # Wrap the legend to the image width.
    wrapped = []
    for line in lines:
        words, cur = line.split(" "), ""
        for word in words:
            trial = f"{cur} {word}".strip()
            if d.textlength(trial, font=font) > w - 16 * scale and cur:
                wrapped.append(cur)
                cur = word
            else:
                cur = trial
        wrapped.append(cur)
    out = Image.new("RGB", (w, h + line_h * len(wrapped) + 12 * scale), (251, 247, 241))
    out.paste(canvas, (0, 0))
    od = ImageDraw.Draw(out)
    for i, line in enumerate(wrapped):
        od.text((8 * scale, h + 6 * scale + i * line_h), line, fill=(30, 59, 47), font=font)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pipeline", choices=["hybrid", "classic"], default="hybrid")
    ap.add_argument("--title", default="")
    ap.add_argument("--json", type=Path, help="also save the raw result as JSON")
    args = ap.parse_args()

    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    if args.pipeline == "classic":
        from pic2plate.classic.detector import FoodDetector
        from pic2plate.classic.model import GroceryClassifier
        from pic2plate.classic.pipeline import VisionPipeline
        pipe = VisionPipeline(GroceryClassifier(ROOT / "models" / "pic2plate_resnet18.pth"), FoodDetector())
        result = pipe.analyze(image)
    else:
        from pic2plate.vision import build_pipeline
        result = build_pipeline().analyze(image)

    draw(image, result, args.title).save(args.out, quality=90)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))
    print("found:", [i["ingredient"] for i in result["ingredients"]])


if __name__ == "__main__":
    main()
