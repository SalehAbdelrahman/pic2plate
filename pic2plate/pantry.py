"""Pantry staples: things most kitchens already have, so recipes needing them aren't penalised.

Staples are not used to *search* (every recipe contains salt); they are subtracted from
each recipe's missing-ingredient list, so ranking reflects what you would actually
need to buy.
"""
from __future__ import annotations

import re

# (group, items, on by default)
STAPLES = [
    ("Basics", ["salt", "black pepper", "olive oil", "vegetable oil", "butter", "sugar",
                "flour", "water", "vinegar", "soy sauce", "stock"], True),
    ("Spices & herbs", ["garlic powder", "onion powder", "cumin", "paprika", "chili powder",
                        "turmeric", "cinnamon", "oregano", "thyme", "basil", "bay leaf",
                        "chili flakes", "curry powder", "ginger powder", "nutmeg",
                        "coriander", "rosemary", "parsley"], True),
    ("Often on hand", ["eggs", "milk", "rice", "pasta", "baking powder", "baking soda",
                       "honey", "mustard", "tomato paste", "garlic", "onion",
                       "lemon juice"], False),
]
DEFAULT_PANTRY = [i for _, items, on in STAPLES if on for i in items]

# Recipe ingredient names that mean a staple under a different name.
_ALIASES = {
    "pepper": "black pepper", "ground pepper": "black pepper", "peppercorns": "black pepper",
    "oil": "vegetable oil", "sunflower oil": "vegetable oil", "canola oil": "vegetable oil",
    "rapeseed oil": "vegetable oil", "cooking oil": "vegetable oil",
    "chilli powder": "chili powder", "chilli flakes": "chili flakes",
    "red pepper flakes": "chili flakes", "crushed red pepper": "chili flakes",
    "bay leaves": "bay leaf", "egg": "eggs", "ground ginger": "ginger powder",
    "chicken stock": "stock", "vegetable stock": "stock", "beef stock": "stock",
    "stock cube": "stock", "broth": "stock", "chicken broth": "stock",
    "vegetable broth": "stock", "bicarbonate of soda": "baking soda",
    "garlic clove": "garlic", "garlic cloves": "garlic", "onions": "onion",
    "plain flour": "flour", "all-purpose flour": "flour", "all purpose flour": "flour",
    "coriander leaves": "coriander", "cilantro": "coriander", "fresh parsley": "parsley",
}
# Endings that look like a staple but aren't one ("tomato stock" is fine, "red pepper" is not).
_NOT_STAPLE = {"red pepper", "green pepper", "yellow pepper", "bell pepper", "chili pepper",
               "cayenne pepper", "jalapeno pepper", "peanut butter", "almond butter",
               "coconut milk", "almond milk", "oat milk", "soy milk", "rice noodles",
               "rice vinegar", "rice wine", "egg noodles"}


def _norm(name: str) -> str:
    name = re.sub(r"[^a-z\- ]", " ", name.lower())
    return re.sub(r"\s+", " ", name).strip()


def covers(ingredient: str, pantry: set[str]) -> bool:
    """True if a recipe ingredient is satisfied by something in the pantry."""
    n = _norm(ingredient)
    if any(n == x or n.endswith(" " + x) for x in _NOT_STAPLE):
        return False
    if n == "salt and pepper":
        return {"salt", "black pepper"} <= pantry
    if _ALIASES.get(n) in pantry:
        return True
    # "sea salt", "ground cumin", "extra virgin olive oil", "unsalted butter", ...
    return any(n == s or n.endswith(" " + s) or n == s + "s" for s in pantry)
