# Pic2Plate

**Snap your groceries, get dinner.** Pic2Plate recognises groceries in photos with a fine-tuned
ResNet-18, turns them into an ingredient list you can edit, and suggests recipes that use as
much of what you already have as possible.

![Scanning groceries](docs/screenshot-scan.jpg)
![Recipe suggestions](docs/screenshot-recipes.jpg)

## Features

- **Image recognition.** Upload photos, drag and drop them, or use your webcam or phone camera. Each photo is classified into one of 81 grocery items (fruit, vegetables, dairy and juices).
- **Editable ingredient list.** Detected items show their confidence and can be removed. Low-confidence guesses are flagged instead of being added silently, and you can type in anything the model missed.
- **Recipe matching.** Recipes are ranked by how many of your ingredients they use, with filters for vegetarian, vegan, gluten-free, dairy-free and no pork or alcohol.
- **Works with no setup.** Recipes come from [TheMealDB](https://www.themealdb.com/) by default, which needs no API key. Add a [Spoonacular](https://spoonacular.com/food-api) key for a larger catalogue and stricter diet filtering.

## Quick start

Requires Python 3.8+.

```bash
git clone https://github.com/SalehAbdelrahman/pic2plate.git
cd pic2plate
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open <http://localhost:5000> and click **Try sample photos** if you don't have groceries to hand.

To use Spoonacular instead of TheMealDB, copy `.env.example` to `.env` and set `SPOONACULAR_API_KEY`.

> The camera needs a secure context, so it works on `localhost` or over HTTPS. Uploading photos works anywhere.

## How it works

```
photo ──► ResNet-18 (81 classes, sigmoid) ──► label → ingredient map ──► recipe API ──► ranked + filtered
```

1. **Recognise.** A ResNet-18 pretrained on ImageNet is fine-tuned as a multi-label classifier (`BCEWithLogitsLoss`) on 1,848 training images.
2. **Normalise.** Dataset labels are brand- or variety-specific ("Granny-Smith", "Arla-Standard-Milk"), so [`pic2plate/labels.py`](pic2plate/labels.py) maps each one to a generic ingredient (`apple`, `milk`).
3. **Match.** [`pic2plate/recipes.py`](pic2plate/recipes.py) queries Spoonacular's `complexSearch` or TheMealDB. With TheMealDB, it searches each ingredient in parallel, ranks meals by overlap and applies the dietary filters itself.

### Model performance

| Split | Images | Top-1 accuracy |
|-------|-------:|---------------:|
| Validation | 529 | 97.7% |
| Test | 263 | 94.3% |

The weakest classes are visually similar varieties, such as floury and solid potatoes or the different apple types. Photos with one item per frame work best, and accuracy drops on cluttered real-world shots that look unlike the dataset.

Reproduce these numbers, or retrain the model:

```bash
python training/evaluate.py --split test
python training/train.py --epochs 50     # writes models/pic2plate_resnet18.pth
```

## Project structure

```
app.py                  Flask server: page, /api/predict, /api/recipes
pic2plate/
  model.py              model loading + inference
  labels.py             class names and label → ingredient mapping
  recipes.py            Spoonacular and TheMealDB providers
templates/index.html    single-page UI
static/                 CSS, JS, logo, sample photos
models/                 trained weights (ResNet-18, 45 MB)
training/               training and evaluation scripts
dataset/                train/valid/test splits (Roboflow multi-label export)
```

### API

| Endpoint | Body | Returns |
|----------|------|---------|
| `POST /api/predict` | `multipart/form-data` with one or more `images` | `{results: [{filename, predictions: [{label, ingredient, confidence, confident}]}]}` |
| `POST /api/recipes` | `{"ingredients": ["carrot", "onion"], "filters": ["vegan"]}` | `{recipes: [{title, image, url, minutes, used, missed}], provider}` |

## Background

Pic2Plate started as a team project for ELEC 290 at Queen's University. The original version ran on a
Raspberry Pi 5 with a camera module. This version is a standalone web app with a rebuilt backend and UI.

## Acknowledgements

- Marcus Klasson et al. for the [GroceryStore dataset](https://github.com/marcusklasson/GroceryStoreDataset)
- [TheMealDB](https://www.themealdb.com/) and [Spoonacular](https://spoonacular.com/food-api) for recipe data

## License

[MIT](LICENSE)
