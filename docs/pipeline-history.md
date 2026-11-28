# How the vision pipeline evolved

Pic2Plate's job is to look at a photo of a fridge shelf, a grocery haul or a pile of food on the
counter, and work out which ingredients are in it. This page records the approaches that were
tried, how each was measured, and why the current design replaced them. Every number here can be
reproduced with the scripts in [`training/`](../training) and [`scripts/`](../scripts).

| Version | Pipeline | Where it stands |
|---|---|---|
| v1 | ResNet-18 classifier on the whole photo | Works on single-item close-ups only |
| v2 | COCO Faster R-CNN boxes → ResNet-18 on each crop | Finds several items, but noisy |
| v3 | v2 + class-agnostic RPN proposals, tuned voting, crop fine-tuning | 0.80 F1 on benchmark scenes, still fails on real photos |
| **v4** | **Claude identifies items → OWLv2 draws the boxes** | **Current** |

The code for v1 to v3 is kept in [`pic2plate/classic/`](../pic2plate/classic).

---

## v1: whole-image classification

The original course project fine-tuned an ImageNet ResNet-18 on 1,848 photos from the
[GroceryStore dataset](https://github.com/marcusklasson/GroceryStoreDataset). There are 81 classes,
mostly fruit, vegetables, dairy and juice from a Swedish supermarket, and every photo shows a single
kind of item filling the frame.

- **Test accuracy:** 94.3% top-1 (263 photos), 97.7% on validation.
- **The catch:** it answers "what is this photo of?", not "what is in this photo?". Given a photo
  with four different items, it either picks one or returns nothing confident. On the synthetic
  multi-item scenes described below it found about 1% of the items.

## v2: detect, then classify

To handle several items per photo, a detection stage was added in front of the classifier:

1. A **Faster R-CNN (MobileNetV3-FPN) pretrained on COCO** proposes boxes. Classes that are never
   groceries (people, furniture, appliances) are dropped.
2. Each box is cropped and classified by the ResNet-18.
3. If the classifier isn't sure, COCO's own label is used for the five foods COCO knows (banana,
   apple, orange, broccoli, carrot).

On 2×2 and 3×3 grids of test photos this went from about 1% to roughly 50–56% recall. But it also
reported **1.38 wrong ingredients for every single-item photo**, against 0.03 for v1.

Looking at individual failures showed two structural problems:

- **COCO only proposes COCO-like objects.** In a grid of carrots, bananas, an avocado and onions,
  the detector boxed every carrot and banana and **found nothing at all for the avocado or the
  onions**. Most groceries, and almost all packaged food, aren't among COCO's 80 classes.
- **The classifier fails on crops.** It was trained on full-frame piles, so a crop of one carrot
  looked like nothing it had seen. Single carrots came back as "mandarin" with 95% confidence, and
  banana pieces as "honeydew".

## v3: class-agnostic proposals, tuned voting, crop fine-tuning

Three fixes, each aimed at one of those problems:

- **Region Proposal Network proposals.** Faster R-CNN's RPN stage is class-agnostic ("there's an
  object here"), so its top proposals were taken from the same forward pass and classified as well.
- **Tuned aggregation.** A box only counts if the classifier is confident enough, and an
  ingredient is only reported if one box is very confident. The thresholds were grid-searched on
  the validation split.
- **Crop fine-tuning.** The ResNet-18 was fine-tuned for 8 epochs with `RandomResizedCrop` down to
  12% of the frame, so it learns partial views and single items.

To measure this more honestly, the benchmark was changed from neat grids to **3–6 photos pasted at
random positions and sizes** on a plain background
([`training/evaluate_pipeline.py`](../training/evaluate_pipeline.py)). Results on the held-out test
split (200 single-item photos, 100 scenes):

| Pipeline | Single item: true item found | Wrong extras per photo | Scenes: recall | Precision | F1 |
|---|---|---|---|---|---|
| v1 whole-image only | 90.5% | 0.03 | 2.0% | 23.1% | 0.04 |
| v3 detect + classify | 89.5% | 0.78 | 66.1% | 72.1% | 0.69 |
| v3 + crop fine-tuned classifier | **94.5%** | 0.81 | **79.6%** | **80.5%** | **0.80** |

Crop fine-tuning helped more than any threshold change. Thresholds were tuned with the original
weights and not re-tuned afterwards. The fine-tuned weights are in
`models/pic2plate_resnet18_crops.pth` (reproduce with
`python training/evaluate_pipeline.py --split test --weights models/pic2plate_resnet18_crops.pth`).
Even so, the pipeline still reports about 0.8 wrong ingredients for every single-item photo.

The crop fine-tune kept validation accuracy on full photos at 97.4% (vs 97.7%), so it learned crops
without forgetting full-frame photos.

### What happened on a real photo

The benchmarks are still built from the model's own dataset. A real grocery haul is much harder:

![Classic pipeline on a real grocery haul](images/classic-pipeline-grocery-haul.jpg)

With the original classifier weights, out of roughly 25 kinds of food, the pipeline found bananas and
carrots. It labelled a **wine bottle "eggplant" with 100% confidence** and the lemons "orange", and it
missed the eggs, chicken, turkey, mushrooms, cauliflower, broccoli, green beans, guacamole, yogurt
and cans entirely.

![Classic pipeline with the crop-fine-tuned classifier](images/classic-v3-crops-grocery-haul.jpg)

The crop-fine-tuned classifier drops the confident mistakes, but it still finds only bananas and
carrots, and it now boxes the wine bottle as a weak "carrot". Fine-tuning made it more careful, but it
can't see any more of the photo.

No amount of threshold tuning fixes this, for three reasons:

1. **A closed vocabulary of 81 items.** Eggs, chicken, broccoli, cheese and canned goods have no
   class, so they can never be named. With no "unknown" class, they get forced into the nearest
   class the model does know.
2. **Packaged food is identified by its label, not its shape.** "Oven roasted turkey breast" or a
   brand of guacamole can only be recognised by reading the text on the package.
3. **COCO-trained proposals don't suit cluttered piles of packages.**

## v4 (current): a VLM decides *what*, an open-vocabulary detector finds *where*

```
photo ─┬─► Claude (structured output) ─► items + visual queries ─┐
       └─► OWLv2 image encoder (runs at the same time) ─────────┴─► boxes per item
```

1. **Identify.** [`pic2plate/vlm.py`](../pic2plate/vlm.py) sends the photo to Claude with a
   structured-output schema. For each food item, Claude returns a generic, recipe-friendly `name`
   ("chicken thighs"), a `detail` with any label text it can read, `category`, `quantity`,
   `certainty`, and a short `visual_query` describing how the item looks ("package of raw chicken").
   Reading labels and an open vocabulary fix problems 1 and 2.
2. **Locate.** [`pic2plate/grounding.py`](../pic2plate/grounding.py) runs
   **OWLv2** (`google/owlv2-base-patch16-ensemble`), an open-vocabulary detector, with Claude's
   visual queries as prompts. The image and text passes are split, so the slow image encoding runs
   while the Claude request is still in flight. Boxes are filtered per query, de-duplicated across
   queries, and a pile collapses into one box. OWLv2 was chosen over Grounding DINO (tiny) after
   comparing them on the same photo: it found more of the requested items, its labels were cleaner,
   and it was about 3× faster on CPU.
3. **Without an API key**, the app falls back to OWLv2 alone, prompted with a built-in vocabulary
   of ~60 common foods. It's free and works offline, but it can't read labels:

![Local mode on the same photo](images/local-owlv2-grocery-haul.jpg)

Even without Claude, the open-vocabulary detector does better than v3 on this photo. It finds the
lemons, bananas, carrots, eggs, mushrooms, cauliflower and greens. It still guesses at packaged
items and look-alikes, though: the green beans become "asparagus", the bag of onions "sweet
potato", and the packs of chicken aren't found at all.

<!-- HYBRID_RESULT -->

### Trade-offs of v4

- **Cost and dependency.** Each photo is one Claude API call. Local mode keeps the app usable
  without a key.
- **Latency.** On a laptop CPU, OWLv2's image pass takes about 10–20 s. It overlaps with the API call,
  and takes well under a second on a GPU.
- **Boxes are approximate for unusual items.** OWLv2 can miss an item Claude named. The item is
  still listed (marked "not located"), because recipes only need the name.
