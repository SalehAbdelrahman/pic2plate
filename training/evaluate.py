"""Measure top-1 accuracy of the trained model on a dataset split.

    python training/evaluate.py            # test split
    python training/evaluate.py --split valid
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pic2plate.classic.labels import CLASS_NAMES  # noqa: E402
from pic2plate.classic.model import GroceryClassifier  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--weights", default=ROOT / "models" / "pic2plate_resnet18.pth", type=Path)
    parser.add_argument("--show-misses", action="store_true")
    args = parser.parse_args()

    split_dir = ROOT / "dataset" / args.split
    data = pd.read_csv(split_dir / "_classes.csv", skipinitialspace=True)
    clf = GroceryClassifier(args.weights)

    correct = total = 0
    per_class = defaultdict(lambda: [0, 0])
    for _, row in data.iterrows():
        truth = [CLASS_NAMES[i] for i, v in enumerate(row.values[1:]) if int(v) == 1]
        if len(truth) != 1:
            continue
        pred = clf.predict(Image.open(split_dir / row["filename"]))[0]
        hit = pred["label"] == truth[0]
        correct += hit
        total += 1
        per_class[truth[0]][0] += hit
        per_class[truth[0]][1] += 1
        if args.show_misses and not hit:
            print(f"  miss: {row['filename']}  true={truth[0]}  pred={pred['label']} ({pred['confidence']:.2f})")

    print(f"{args.split}: top-1 accuracy {correct}/{total} = {correct / total:.1%}")
    weakest = sorted(per_class.items(), key=lambda kv: kv[1][0] / kv[1][1])[:5]
    print("weakest classes:", ", ".join(f"{c} {h}/{n}" for c, (h, n) in weakest))


if __name__ == "__main__":
    main()
