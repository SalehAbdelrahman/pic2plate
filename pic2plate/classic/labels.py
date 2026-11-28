"""Class labels for the grocery classifier and their plain-English ingredient names.

The model was trained on the GroceryStore dataset, whose classes are often
brand- or variety-specific (e.g. "Arla-Standard-Milk", "Granny-Smith"). Recipe
APIs want generic ingredients ("milk", "apple"), so each class maps to one.
"""

CLASS_NAMES = [
    "Alpro-Blueberry-Soyghurt", "Alpro-Fresh-Soy-Milk", "Alpro-Shelf-Soy-Milk",
    "Alpro-Vanilla-Soyghurt", "Anjou", "Arla-Ecological-Medium-Fat-Milk",
    "Arla-Ecological-Sour-Cream", "Arla-Lactose-Medium-Fat-Milk", "Arla-Medium-Fat-Milk",
    "Arla-Mild-Vanilla-Yoghurt", "Arla-Natural-Mild-Low-Fat-Yoghurt", "Arla-Natural-Yoghurt",
    "Arla-Sour-Cream", "Arla-Sour-Milk", "Arla-Standard-Milk", "Asparagus", "Aubergine",
    "Avocado", "Banana", "Beef-Tomato", "Bravo-Apple-Juice", "Bravo-Orange-Juice",
    "Brown-Cap-Mushroom", "Cabbage", "Cantaloupe", "Carrots", "Conference", "Cucumber",
    "Floury-Potato", "Galia-Melon", "Garant-Ecological-Medium-Fat-Milk",
    "Garant-Ecological-Standard-Milk", "Garlic", "Ginger", "God-Morgon-Apple-Juice",
    "God-Morgon-Orange-Juice", "God-Morgon-Orange-Red-Grapefruit-Juice",
    "God-Morgon-Red-Grapefruit-Juice", "Golden-Delicious", "Granny-Smith",
    "Green-Bell-Pepper", "Honeydew-Melon", "Kaiser", "Kiwi", "Leek", "Lemon", "Lime",
    "Mango", "Nectarine", "Oatly-Natural-Oatghurt", "Oatly-Oat-Milk", "Orange",
    "Orange-Bell-Pepper", "Papaya", "Passion-Fruit", "Peach", "Pineapple", "Pink-Lady",
    "Plum", "Pomegranate", "Red-Beet", "Red-Bell-Pepper", "Red-Delicious",
    "Red-Grapefruit", "Regular-Tomato", "Royal-Gala", "Satsumas", "Solid-Potato",
    "Sweet-Potato", "Tropicana-Apple-Juice", "Tropicana-Golden-Grapefruit",
    "Tropicana-Juice-Smooth", "Tropicana-Mandarin-Morning", "Valio-Vanilla-Yoghurt",
    "Vine-Tomato", "Watermelon", "Yellow-Bell-Pepper", "Yellow-Onion",
    "Yoggi-Strawberry-Yoghurt", "Yoggi-Vanilla-Yoghurt", "Zucchini",
]

_OVERRIDES = {
    "Anjou": "pear", "Conference": "pear", "Kaiser": "pear",
    "Golden-Delicious": "apple", "Granny-Smith": "apple", "Pink-Lady": "apple",
    "Red-Delicious": "apple", "Royal-Gala": "apple",
    "Aubergine": "eggplant", "Brown-Cap-Mushroom": "mushroom", "Carrots": "carrot",
    "Floury-Potato": "potato", "Solid-Potato": "potato", "Sweet-Potato": "sweet potato",
    "Beef-Tomato": "tomato", "Regular-Tomato": "tomato", "Vine-Tomato": "tomato",
    "Galia-Melon": "melon", "Honeydew-Melon": "honeydew", "Satsumas": "mandarin",
    "Red-Beet": "beetroot", "Yellow-Onion": "onion", "Red-Grapefruit": "grapefruit",
    "Green-Bell-Pepper": "bell pepper", "Orange-Bell-Pepper": "bell pepper",
    "Red-Bell-Pepper": "bell pepper", "Yellow-Bell-Pepper": "bell pepper",
    "Alpro-Fresh-Soy-Milk": "soy milk", "Alpro-Shelf-Soy-Milk": "soy milk",
    "Oatly-Oat-Milk": "oat milk", "Arla-Sour-Milk": "buttermilk",
    "Arla-Sour-Cream": "sour cream", "Arla-Ecological-Sour-Cream": "sour cream",
    "Tropicana-Juice-Smooth": "orange juice", "Tropicana-Mandarin-Morning": "orange juice",
    "Tropicana-Golden-Grapefruit": "grapefruit juice",
    "God-Morgon-Red-Grapefruit-Juice": "grapefruit juice",
    "God-Morgon-Orange-Red-Grapefruit-Juice": "orange juice",
}


def to_ingredient(label: str) -> str:
    """Map a raw class label to a generic ingredient name."""
    if label in _OVERRIDES:
        return _OVERRIDES[label]
    lower = label.lower()
    for keyword, name in (("soyghurt", "soy yogurt"), ("oatghurt", "yogurt"),
                          ("yoghurt", "yogurt"), ("apple-juice", "apple juice"),
                          ("orange-juice", "orange juice"), ("milk", "milk")):
        if keyword in lower:
            return name
    return label.replace("-", " ").lower()
