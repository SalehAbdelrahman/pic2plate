"""Pic2Plate web server.

Run with:  python app.py   (then open http://localhost:5000)
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from pic2plate.model import GroceryClassifier
from pic2plate.recipes import FILTERS, RecipeError, make_provider

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

MAX_IMAGES = 12
MAX_INGREDIENTS = 20

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB per request

classifier = GroceryClassifier(
    os.getenv("MODEL_PATH", ROOT / "models" / "pic2plate_resnet18.pth"),
    threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.3")),
)
recipes = make_provider(os.getenv("SPOONACULAR_API_KEY"))


@app.get("/")
def index():
    return render_template("index.html", filters=FILTERS, provider=recipes.name)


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
            image = Image.open(f.stream)
            image.load()
        except (UnidentifiedImageError, OSError):
            results.append({"filename": f.filename, "error": "Not a readable image."})
            continue
        results.append({"filename": f.filename, "predictions": classifier.predict(image)})
    return jsonify(results=results)


@app.post("/api/recipes")
def find_recipes():
    body = request.get_json(silent=True) or {}
    ingredients = body.get("ingredients")
    filters = body.get("filters") or []
    if not isinstance(ingredients, list) or not isinstance(filters, list):
        return jsonify(error="Expected JSON lists for 'ingredients' and 'filters'."), 400

    ingredients = list(dict.fromkeys(
        str(i).strip().lower() for i in ingredients if str(i).strip()
    ))[:MAX_INGREDIENTS]
    filters = [f for f in filters if f in FILTERS]
    if not ingredients:
        return jsonify(error="Add at least one ingredient."), 400

    try:
        found = recipes.search(ingredients, filters)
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
