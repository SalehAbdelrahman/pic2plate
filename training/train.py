"""Train (or fine-tune) the ResNet-18 grocery classifier.

    # from ImageNet weights
    python training/train.py --epochs 50

    # fine-tune the existing model so it also recognises single items / partial views,
    # which is what it sees when classifying detector crops
    python training/train.py --init models/pic2plate_resnet18.pth --epochs 8 --lr 1e-4

The checkpoint with the best validation accuracy is written to --out.
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent.parent


class MultiLabelDataset(Dataset):
    """Roboflow multi-label export: a _classes.csv of filename + one-hot label columns."""

    def __init__(self, split_dir, transform=None):
        self.dir = Path(split_dir)
        self.data = pd.read_csv(self.dir / "_classes.csv", skipinitialspace=True)
        self.filenames = self.data["filename"].values
        self.labels = self.data.iloc[:, 1:].values.astype("float32")
        self.class_names = [c.strip() for c in self.data.columns[1:]]
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        image = Image.open(self.dir / self.filenames[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(self.labels[idx])


# Evaluation preprocessing. Keep in sync with pic2plate/classic/model.py (no normalisation).
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Training augmentation. Random crops down to ~12% of the photo teach the model to
# recognise a single carrot or part of a carton, not only a full-frame pile, which is
# what the detector hands it at inference time.
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.12, 1.0), ratio=(0.5, 2.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.2, 0.03),
    transforms.ToTensor(),
])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=ROOT / "dataset", type=Path)
    parser.add_argument("--out", default=ROOT / "models" / "pic2plate_resnet18.pth", type=Path)
    parser.add_argument("--init", type=Path, help="start from these weights instead of ImageNet")
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--no-augment", action="store_true", help="train on full frames only")
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count() or 1)
    train_ds = MultiLabelDataset(args.data / "train", eval_transform if args.no_augment else train_transform)
    val_ds = MultiLabelDataset(args.data / "valid", eval_transform)
    workers = min(2, os.cpu_count() or 1)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size=64, num_workers=workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet18(weights=None if args.init else ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(train_ds.class_names))
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        scheduler.step()

        model.eval()
        val_loss, correct = 0.0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                val_loss += criterion(logits, labels).item()
                correct += (logits.argmax(1) == labels.argmax(1)).sum().item()
        acc = correct / len(val_ds)
        marker = ""
        if acc > best_acc:
            best_acc = acc
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.out)
            marker = "  (saved)"
        print(f"epoch {epoch:3d}/{args.epochs}  train loss {running / len(train_loader):.4f}"
              f"  val loss {val_loss / len(val_loader):.4f}  val acc {acc:.1%}{marker}", flush=True)

    print(f"best val accuracy {best_acc:.1%}; weights at {args.out}")


if __name__ == "__main__":
    main()
