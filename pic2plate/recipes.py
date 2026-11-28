"""Recipe search backed by Spoonacular (if an API key is set) or TheMealDB (free, no key).

Both providers return recipes in the same shape:
    {id, title, image, url, minutes, used, missed, source}

and find_recipes() adds a "pantry" list of staples the recipe needs that you already have.
"""
from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import requests

from .pantry import covers

TIMEOUT = 10

# Diet filters exposed to the UI. Keys are stable ids used by the frontend.
FILTERS = {
    "vegetarian": "Vegetarian",
    "vegan": "Vegan",
    "gluten-free": "Gluten-free",
    "dairy-free": "Dairy-free",
    "no-pork-alcohol": "No pork or alcohol",
}


class RecipeError(Exception):
    pass


# --------------------------------------------------------------------------- Spoonacular

class SpoonacularProvider:
    name = "spoonacular"
    URL = "https://api.spoonacular.com/recipes/complexSearch"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def search(self, ingredients: list[str], filters: list[str], number: int = 12) -> list[dict]:
        diets, intolerances, exclude = [], [], []
        if "vegan" in filters:
            diets.append("vegan")
        elif "vegetarian" in filters:
            diets.append("vegetarian")
        if "gluten-free" in filters:
            intolerances.append("gluten")
        if "dairy-free" in filters:
            intolerances.append("dairy")
        if "no-pork-alcohol" in filters:
            exclude += ["pork", "bacon", "ham", "lard", "wine", "beer", "rum", "brandy"]

        params = {
            "apiKey": self.api_key,
            "includeIngredients": ",".join(ingredients),
            "fillIngredients": "true",
            "addRecipeInformation": "true",
            "sort": "max-used-ingredients",
            "number": number,
        }
        if diets:
            params["diet"] = ",".join(diets)
        if intolerances:
            params["intolerances"] = ",".join(intolerances)
        if exclude:
            params["excludeIngredients"] = ",".join(exclude)

        try:
            resp = requests.get(self.URL, params=params, timeout=TIMEOUT)
        except requests.RequestException as exc:
            raise RecipeError(f"Could not reach Spoonacular: {exc}") from exc
        if resp.status_code == 402:
            raise RecipeError("Spoonacular daily quota reached. Try again tomorrow.")
        if not resp.ok:
            raise RecipeError(f"Spoonacular returned HTTP {resp.status_code}.")

        return [
            {
                "id": f"sp-{r['id']}",
                "title": r["title"],
                "image": r.get("image"),
                "url": r.get("sourceUrl") or r.get("spoonacularSourceUrl"),
                "minutes": r.get("readyInMinutes"),
                "used": [i["name"] for i in r.get("usedIngredients", [])],
                "missed": [i["name"] for i in r.get("missedIngredients", [])],
                "source": self.name,
            }
            for r in resp.json().get("results", [])
        ]


# --------------------------------------------------------------------------- TheMealDB

_MEALDB = "https://www.themealdb.com/api/json/v1/1"

# Our ingredient names -> TheMealDB's names, where simple matching doesn't find them.
_MEALDB_ALIASES = {
    "eggplant": "Aubergine",
    "zucchini": "Courgettes",
    "bell pepper": "Red Pepper",
    "soy milk": "Soya Milk",
    "soy yogurt": "Yogurt",
    "mandarin": "Orange",
    "apple": "Apples",
}

_MEAT = ["chicken", "beef", "pork", "lamb", "bacon", "ham", "sausage", "fish", "salmon",
         "tuna", "cod", "haddock", "prawn", "shrimp", "anchov", "mince", "turkey", "duck",
         "chorizo", "gelatin", "veal", "goat meat", "mussel", "squid", "crab", "lobster",
         "pancetta", "prosciutto", "salami", "oyster", "fish sauce", "stock cube"]
_DAIRY = ["milk", "butter", "cheese", "cream", "yogurt", "yoghurt", "ghee", "parmesan",
          "mozzarella", "cheddar", "feta", "ricotta", "creme fraiche", "mascarpone"]
_NON_DAIRY = ["coconut milk", "coconut cream", "soya milk", "almond milk", "oat milk",
              "peanut butter", "cocoa butter"]
_EXCLUDE = {
    "vegetarian": _MEAT,
    "vegan": _MEAT + _DAIRY + ["egg", "honey"],
    "gluten-free": ["flour", "bread", "pasta", "spaghetti", "noodle", "couscous", "barley",
                    "breadcrumb", "tortilla", "pastry", "soy sauce", "lasagne", "penne",
                    "macaroni", "biscuit", "digestive", "bulgur", "semolina", "rye"],
    "dairy-free": _DAIRY,
    "no-pork-alcohol": ["pork", "bacon", "ham", "lard", "pancetta", "chorizo", "prosciutto",
                        "salami", "wine", "beer", "rum", "brandy", "sherry", "vodka", "cider",
                        "whisky", "bourbon", "marsala", "kirsch"],
}


def _mealdb_get(path: str, **params) -> dict:
    try:
        resp = requests.get(f"{_MEALDB}/{path}", params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except (requests.RequestException, ValueError) as exc:
        raise RecipeError(f"Could not reach TheMealDB: {exc}") from exc


@lru_cache(maxsize=1)
def _mealdb_ingredients() -> dict[str, str]:
    """All of TheMealDB's ingredient names, keyed by lowercase name."""
    meals = _mealdb_get("list.php", i="list").get("meals") or []
    return {m["strIngredient"].lower(): m["strIngredient"] for m in meals}


def _mealdb_name(ingredient: str) -> str | None:
    known = _mealdb_ingredients()
    word = ingredient.lower().strip()
    if word in _MEALDB_ALIASES:
        return _MEALDB_ALIASES[word]
    for candidate in (word, word + "s", word + "es"):
        if candidate in known:
            return known[candidate]
    # Fall back to the shortest name that starts with the word, e.g. "pineapple" -> "Pineapple Chunks".
    starts = [k for k in known if re.match(rf"{re.escape(word)}s?\b", k)]
    return known[min(starts, key=len)] if starts else None


@lru_cache(maxsize=256)
def _meals_with(mealdb_ingredient: str) -> tuple[str, ...]:
    meals = _mealdb_get("filter.php", i=mealdb_ingredient).get("meals") or []
    return tuple(m["idMeal"] for m in meals)


@lru_cache(maxsize=512)
def _meal_details(meal_id: str) -> dict | None:
    meals = _mealdb_get("lookup.php", i=meal_id).get("meals")
    return meals[0] if meals else None


_MEAT_CATEGORIES = {"beef", "chicken", "lamb", "pork", "seafood", "goat"}


def _meal_violates(meal: dict, ingredients: list[str], filters: list[str]) -> bool:
    category = (meal.get("strCategory") or "").lower()
    title = meal["strMeal"].lower()
    if {"vegan", "vegetarian"} & set(filters):
        if category in _MEAT_CATEGORIES or any(m in title for m in _MEAT):
            return True
    if "gluten-free" in filters and category == "pasta":
        return True
    if "no-pork-alcohol" in filters and category == "pork":
        return True
    return any(_violates(i, filters) for i in ingredients)


def _violates(ingredient: str, filters: list[str]) -> bool:
    name = ingredient.lower()
    for f in filters:
        if f in ("vegan", "dairy-free") and any(x in name for x in _NON_DAIRY):
            continue
        if any(bad in name for bad in _EXCLUDE.get(f, [])):
            return True
    return False


class MealDBProvider:
    name = "themealdb"

    def search(self, ingredients: list[str], filters: list[str], number: int = 12) -> list[dict]:
        resolved = {ing: _mealdb_name(ing) for ing in ingredients}
        lookups = sorted({v for v in resolved.values() if v})
        if not lookups:
            return []

        with ThreadPoolExecutor(max_workers=8) as pool:
            id_lists = list(pool.map(_meals_with, lookups))
        hits = Counter(mid for ids in id_lists for mid in ids)
        # Look at more candidates than needed, since diet filters may discard some.
        candidates = [mid for mid, _ in hits.most_common(number * 2)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            details = list(pool.map(_meal_details, candidates))

        wanted = {v.lower(): k for k, v in resolved.items() if v}
        results = []
        for meal in details:
            if not meal:
                continue
            meal_ings = [
                (meal.get(f"strIngredient{i}") or "").strip()
                for i in range(1, 21)
            ]
            meal_ings = list(dict.fromkeys(m for m in meal_ings if m))
            if filters and _meal_violates(meal, meal_ings, filters):
                continue
            used = [m for m in meal_ings if m.lower() in wanted]
            missed = [m for m in meal_ings if m.lower() not in wanted]
            results.append({
                "id": f"mdb-{meal['idMeal']}",
                "title": meal["strMeal"],
                "image": meal.get("strMealThumb"),
                "url": meal.get("strSource") or meal.get("strYoutube")
                       or f"https://www.themealdb.com/meal/{meal['idMeal']}",
                "minutes": None,
                "used": used,
                "missed": missed,
                "source": self.name,
            })
        return results


def make_provider(spoonacular_key: str | None):
    return SpoonacularProvider(spoonacular_key) if spoonacular_key else MealDBProvider()


def find_recipes(provider, ingredients: list[str], filters: list[str],
                 pantry: list[str], number: int = 12) -> list[dict]:
    """Search, move pantry staples out of each recipe's missing list, and rank.

    Ranking: most of your scanned ingredients used first, then fewest things to buy.
    """
    stock = {p.lower() for p in pantry}
    results = provider.search(ingredients, filters, number=number * 2)
    for r in results:
        r["pantry"] = [m for m in r["missed"] if covers(m, stock)]
        r["missed"] = [m for m in r["missed"] if not covers(m, stock)]
    results.sort(key=lambda r: (-len(r["used"]), len(r["missed"])))
    return results[:number]
