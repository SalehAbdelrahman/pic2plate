"""Stage 1 of the hybrid pipeline: a vision-language model lists the food in a photo.

Claude reads the whole photo, including package labels, and returns a structured
inventory. Each item comes with a short ``visual_query`` that stage 2 (the
open-vocabulary detector) uses to draw its boxes.
"""
from __future__ import annotations

import base64
import io
import os
from typing import List, Literal

import anthropic
from PIL import Image
from pydantic import BaseModel, Field

DEFAULT_MODEL = "claude-opus-5-5"

Category = Literal["produce", "meat", "seafood", "dairy", "eggs", "bakery", "grains & pasta",
                   "canned & jarred", "condiments & sauces", "frozen", "snacks", "beverages", "other"]


class FoodItem(BaseModel):
    name: str = Field(description="Generic ingredient name as a recipe would write it: lowercase, "
                                  "e.g. 'chicken thighs', 'eggs', 'cauliflower', 'greek yogurt'.")
    detail: str = Field(description="What exactly it is, including brand or label text you can read, "
                                    "e.g. 'Trader Joe's organic free-range eggs, 1 dozen'.")
    category: Category
    quantity: str = Field(description="Rough amount visible, e.g. '2 bunches', '1 pack', 'about 6'.")
    visual_query: str = Field(description="2-6 word description of how it looks in this photo, used by "
                                          "an object detector to find it, e.g. 'egg carton', "
                                          "'package of raw chicken', 'bunch of bananas'.")
    certainty: Literal["high", "medium", "low"]


class Inventory(BaseModel):
    items: List[FoodItem]


SYSTEM_PROMPT = """You catalogue the food in photos so a cooking app can suggest meals.

List every distinct food item you can see: fresh produce, meat, dairy, packaged and canned goods, \
condiments, drinks. Read package labels to identify packaged food. Merge several of the same thing \
into one item with a quantity. Leave out anything that isn't food or drink, and don't guess at \
items you can't actually see. Use 'low' certainty when you can only partly make an item out.

Keep `name` generic and recipe-friendly so it can be matched against recipe ingredients; put brand \
names and label text in `detail`. Write `visual_query` as a short, purely visual description of the \
item as it appears in this photo (its shape, packaging or colour), not its brand."""


class VisionError(Exception):
    pass


class FoodIdentifier:
    def __init__(self, api_key: str | None = None, model: str | None = None, effort: str | None = None):
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model = model or os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.getenv("CLAUDE_EFFORT", "medium")

    def identify(self, image: Image.Image) -> list[FoodItem]:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, "JPEG", quality=90)
        data = base64.standard_b64encode(buf.getvalue()).decode()

        try:
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                # If a safety classifier declines, the API retries on a fallback model in the same call.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": self.effort},
                output_format=Inventory,
                system=SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                        {"type": "text", "text": "List the food in this photo."},
                    ],
                }],
            )
        except anthropic.AuthenticationError as exc:
            raise VisionError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in .env.") from exc
        except anthropic.RateLimitError as exc:
            raise VisionError("Rate limited by the Anthropic API. Try again in a moment.") from exc
        except anthropic.APIStatusError as exc:
            raise VisionError(f"Anthropic API error ({exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise VisionError("Could not reach the Anthropic API.") from exc

        if response.stop_reason == "refusal":
            raise VisionError("The model declined to analyze this photo.")
        if response.stop_reason == "max_tokens" or response.parsed_output is None:
            raise VisionError("The model's answer was cut off. Try a less cluttered photo.")
        return response.parsed_output.items
