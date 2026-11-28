"""Pic2Plate web server.

Run with:  python app.py   (then open http://localhost:5000)
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

from pic2plate.pantry import DEFAULT_PANTRY, STAPLES
from pic2plate.recipes import FILTERS, RecipeError, find_recipes, make_provider
from pic2plate.vision import VisionError, build_pipeline

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

MAX_IMAGES = 12
MAX_INGREDIENTS = 30
MAX_PANTRY = 100

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB per request

vision = build_pipeline()  # hybrid (Claude + OWLv2) with ANTHROPIC_API_KEY, else OWLv2 only
recipes = make_provider(os.getenv("SPOONACULAR_API_KEY"))


@app.get("/")
def index():
    return render_template(
        "index.html", filters=FILTERS, provider=recipes.name, vision_mode=vision.mode,
        staples=STAPLES, default_pantry=DEFAULT_PANTRY,
        samples=sorted(p.name for p in (ROOT / "static" / "img" / "samples").glob("*.jpg")),
    )


@app.post("/api/predict")
def predict():
    files = request.files.getlist("images")
    if not files:
        return jsonify(error="Upload at least one image."), 400
    if len(files) > MAX_IMAGES:
        return jsonify(error=f"Up to {MAX_IMAGES} images at a time."), 400

    results = []
    for f in files:
        try:
            image = ImageOps.exif_transpose(Image.open(f.stream))
            image.load()
        except (UnidentifiedImageError, OSError):
            results.append({"filename": f.filename, "error": "Not a readable image."})
            continue
        try:
            results.append({"filename": f.filename, **vision.analyze(image)})
        except VisionError as exc:
            results.append({"filename": f.filename, "error": str(exc)})
    return jsonify(results=results)


def _clean_list(value, limit):
    if not isinstance(value, list):
        return None
    return list(dict.fromkeys(str(v).strip().lower() for v in value if str(v).strip()))[:limit]


@app.post("/api/recipes")
def search_recipes():
    body = request.get_json(silent=True) or {}
    ingredients = _clean_list(body.get("ingredients"), MAX_INGREDIENTS)
    filters = _clean_list(body.get("filters", []), len(FILTERS))
    pantry = _clean_list(body.get("pantry", DEFAULT_PANTRY), MAX_PANTRY)
    if ingredients is None or filters is None or pantry is None:
        return jsonify(error="Expected JSON lists for 'ingredients', 'filters' and 'pantry'."), 400
    if not ingredients:
        return jsonify(error="Add at least one ingredient."), 400

    try:
        found = find_recipes(recipes, ingredients, [f for f in filters if f in FILTERS], pantry)
    except RecipeError as exc:
        return jsonify(error=str(exc)), 502
    return jsonify(recipes=found, provider=recipes.name)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Images are too large (25 MB max per request)."), 413


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG") == "1",
    )
