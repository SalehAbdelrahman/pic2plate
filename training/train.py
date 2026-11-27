"""Fine-tune ResNet-18 on the grocery dataset.

    python training/train.py --epochs 50

Writes weights to models/pic2plate_resnet18.pth by default.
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


# Keep in sync with pic2plate/model.py.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=ROOT / "dataset", type=Path)
    parser.add_argument("--out", default=ROOT / "models" / "pic2plate_resnet18.pth", type=Path)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    args = parser.parse_args()

    train_ds = MultiLabelDataset(args.data / "train", transform)
    val_ds = MultiLabelDataset(args.data / "valid", transform)
    workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(train_ds.class_names))
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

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

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                val_loss += criterion(model(images), labels).item()
        print(f"epoch {epoch:3d}/{args.epochs}  train loss {running / len(train_loader):.4f}"
              f"  val loss {val_loss / len(val_loader):.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"saved weights to {args.out}")


if __name__ == "__main__":
    main()
