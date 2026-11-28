# Pic2Plate

**Snap your groceries, get dinner.** Photograph your fridge, a grocery haul or a pile of food on the
counter. Pic2Plate identifies every item, shows where it found each one, and suggests meals you
can make with what you have, assuming the basics like salt, oil and spices are already in your
cupboard.

![Scanning groceries](docs/screenshot-scan.jpg)

## How it works

```
photo ─┬─► Claude (structured output) ─► items + visual queries ─┐
       └─► OWLv2 image encoder (runs at the same time) ─────────┴─► boxes per item ─► recipes
```

1. **Identify.** Claude, a vision-language model, reads the whole photo, including package labels,
   and returns a structured list: a recipe-friendly name, label details, quantity, category and
   certainty for every food item, plus a short visual description of each.
2. **Locate.** [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), an
   open-vocabulary object detector, uses those descriptions to draw a box around each item. Its
   image pass runs in parallel with the Claude request.
3. **Review.** You confirm the list, remove mistakes, add anything missed, and choose which
   pantry staples you already have.
4. **Match.** Recipes are ranked by how many of your items they use, then by how few ingredients
   you'd need to buy. Pantry staples count as already owned.

**Without an API key** the app runs in local mode: OWLv2 alone with a built-in vocabulary of ~60
common foods. It's free and offline, but less accurate because it can't read labels.

This is the fourth version of the vision pipeline. The first three used a ResNet-18 trained on 81
grocery classes, first on whole photos and then behind a COCO object detector. They scored 94% on
their own test set but could identify almost nothing in a real grocery haul.
**[docs/pipeline-history.md](docs/pipeline-history.md)** covers each version, how it was measured,
and why it was replaced.

| Classic pipeline (v3) | Local mode (OWLv2 only) |
|---|---|
| ![](docs/images/classic-pipeline-grocery-haul.jpg) | ![](docs/images/local-owlv2-grocery-haul.jpg) |

## Features

- **Multi-item photos.** Fridge shelves, grocery hauls, countertops, or single items.
- **Reads packaging.** In hybrid mode, packaged goods are identified from their labels.
- **Detection viewer.** Click a photo to see each item's box, label details and quantity.
- **Pantry staples.** Salt, oils and common spices are assumed by default. You can edit the list,
  and it's saved in your browser.
- **Diet filters.** Vegetarian, vegan, gluten-free, dairy-free, and no pork or alcohol.
- **Recipe sources.** [TheMealDB](https://www.themealdb.com/) needs no key;
  [Spoonacular](https://spoonacular.com/food-api) is used if a key is set.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/SalehAbdelrahman/pic2plate.git
cd pic2plate
python -m venv .venv && source .venv/bin/activate
# CPU-only PyTorch is much smaller; skip this line if you have a CUDA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp .env.example .env      # then add your ANTHROPIC_API_KEY
python app.py
```

Open <http://localhost:5000>. The first run downloads the OWLv2 weights (~620 MB) to the Hugging
Face cache.

| Setting (`.env`) | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Enables hybrid mode. [Get a key](https://console.anthropic.com/) |
| `CLAUDE_MODEL`, `CLAUDE_EFFORT` | Model and effort for identification (default `claude-opus-5-5`, `medium`) |
| `SPOONACULAR_API_KEY` | Optional. Use Spoonacular instead of TheMealDB for recipes |

> On a laptop CPU, a photo takes roughly 10–30 s to analyse, mostly OWLv2's image pass. On a
> GPU it's a few seconds, dominated by the API call. The camera needs `localhost` or HTTPS;
> uploads work anywhere.

## Project structure

```
app.py                     Flask server: page, /api/predict, /api/recipes
pic2plate/
  vision.py                hybrid pipeline (and local fallback)
  vlm.py                   Claude: photo → structured inventory
  grounding.py             OWLv2: text queries → boxes
  pantry.py                pantry staples and matching
  recipes.py               TheMealDB / Spoonacular search and ranking
  classic/                 v1-v3 pipeline (ResNet-18 + COCO detector), kept for reference
templates/, static/        single-page UI
scripts/annotate.py        run a pipeline on a photo and save the annotated result
training/                  classic model training and benchmarks
models/                    classic ResNet-18 weights
dataset/                   GroceryStore train/valid/test splits (classic pipeline)
docs/                      pipeline history, comparison images, screenshots
```

### API

| Endpoint | Body | Returns |
|----------|------|---------|
| `POST /api/predict` | `multipart/form-data` with one or more `images` | `{results: [{mode, size, objects: [{box, ingredient, detail, confidence}], ingredients: [{ingredient, detail, category, quantity, certainty, boxes}]}]}` |
| `POST /api/recipes` | `{"ingredients": [...], "filters": ["vegan"], "pantry": ["salt", ...]}` | `{recipes: [{title, image, url, minutes, used, missed, pantry}], provider}` |

## Background

Pic2Plate started as a team project for ELEC 290 at Queen's University. The original ran on a
Raspberry Pi 5 with a camera module and a classifier trained on the GroceryStore dataset. This
version is a standalone web app with a rebuilt vision pipeline, backend and UI.

## Acknowledgements

- Marcus Klasson et al. for the [GroceryStore dataset](https://github.com/marcusklasson/GroceryStoreDataset)
- [OWLv2](https://arxiv.org/abs/2306.09683) (Minderer et al.) via Hugging Face Transformers
- [TheMealDB](https://www.themealdb.com/) and [Spoonacular](https://spoonacular.com/food-api) for recipe data

## License

[MIT](LICENSE)
