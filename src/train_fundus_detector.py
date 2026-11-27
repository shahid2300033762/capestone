import os
import sys
import time
import random
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from torchvision import transforms

from src.config import load_config
from src.utils import set_seed, get_device, ensure_dirs, save_json, get_logger

logger = get_logger("FundusDetectorTrainer")

class FundusBinaryModel(nn.Module):
    """ResNet18 binary classifier: Class 0 = Non-Fundus, Class 1 = Fundus."""
    def __init__(self, pretrained: bool = True):
        super(FundusBinaryModel, self).__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

def generate_synthetic_non_fundus_images(output_dir: str, num_samples: int = 400):
    """
    Generate diverse synthetic non-fundus negative samples:
    - Handwritten notes, text documents, flowcharts with colored highlighter boxes
    - Dark & light background screenshots
    - Random natural photos, textures, geometry, diagrams
    """
    ensure_dirs([output_dir])
    sample_paths = []

    topics = [
        "Reinforcement Learning (CO-2) - Numerical Examples",
        "Deep Neural Networks & Convolutional Layers",
        "Database Systems & Relational Algebra",
        "Calculus II: Line Integrals & Vector Fields",
        "Data Structures: Binary Search Trees & Graphs"
    ]

    bg_colors = [
        (255, 255, 255), (245, 245, 240), (235, 240, 245),
        (30, 30, 35), (15, 20, 30), (250, 248, 235)
    ]

    box_colors = [
        (255, 200, 200), (200, 255, 200), (200, 200, 255),
        (255, 255, 180), (255, 200, 255), (220, 220, 220)
    ]

    for i in range(num_samples):
        w, h = random.choice([(400, 400), (500, 400), (600, 450), (512, 512)])
        bg = random.choice(bg_colors)
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)

        # Draw note/diagram features
        if random.random() < 0.7:
            # Add colored highlighter boxes (like handwritten notes)
            for _ in range(random.randint(2, 6)):
                bx0 = random.randint(10, w - 80)
                by0 = random.randint(10, h - 80)
                bx1 = bx0 + random.randint(50, 150)
                by1 = by0 + random.randint(40, 100)
                draw.rectangle([bx0, by0, bx1, by1], fill=random.choice(box_colors), outline=(50, 50, 50))
                draw.text((bx0 + 5, by0 + 5), f"Note {random.randint(1, 99)}", fill=(0, 0, 0))

            # Add text lines / equations
            for line_y in range(20, h - 20, random.randint(15, 30)):
                draw.line([(20, line_y), (random.randint(100, w - 20), line_y)], fill=(80, 80, 80), width=random.randint(1, 3))
        else:
            # Add geometric shapes / natural non-fundus patterns
            for _ in range(random.randint(5, 15)):
                x0, y0 = random.randint(0, w), random.randint(0, h)
                x1, y1 = x0 + random.randint(20, 100), y0 + random.randint(20, 100)
                col = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                if random.random() < 0.5:
                    draw.ellipse([x0, y0, x1, y1], fill=col)
                else:
                    draw.rectangle([x0, y0, x1, y1], fill=col)

        # Add optional dark outer padding margin (like a photographed note on dark table)
        if random.random() < 0.4:
            padded = Image.new("RGB", (w + 80, h + 80), (14, 17, 23))
            padded.paste(img, (40, 40))
            img = padded

        save_path = os.path.join(output_dir, f"neg_sample_{i:04d}.png")
        img.save(save_path)
        sample_paths.append(save_path)

    logger.info(f"Generated {len(sample_paths)} synthetic non-fundus negative samples in {output_dir}")
    return sample_paths

class FundusBinaryDataset(Dataset):
    """Dataset for training Stage 1 Fundus vs Non-Fundus Binary Detector."""
    def __init__(self, positive_paths: list, negative_paths: list, transform=None):
        self.samples = [(p, 1) for p in positive_paths] + [(p, 0) for p in negative_paths]
        random.shuffle(self.samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path)
            if img.mode != "RGB":
                img = img.convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (0, 0, 0))

        if self.transform:
            img = self.transform(img)

        return img, label

def train_fundus_detector(config_path: str = "config.yaml", epochs: int = 5):
    """Train robust Stage 1 binary Fundus vs Non-Fundus classifier."""
    cfg = load_config(config_path)
    set_seed(cfg.seed)
    device = get_device()

    train_csv = os.path.join(cfg.output_dirs["data_splits"], "train.csv")
    if not os.path.exists(train_csv):
        raise FileNotFoundError("train.csv split not found!")

    df = pd.read_csv(train_csv)
    positive_paths = df["image_path"].tolist()
    logger.info(f"Loaded {len(positive_paths)} positive fundus images from training split.")

    neg_dir = os.path.join("data", "non_fundus_negatives")
    negative_paths = generate_synthetic_non_fundus_images(neg_dir, num_samples=min(len(positive_paths), 500))

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = FundusBinaryDataset(positive_paths, negative_paths, transform=transform_train)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    model = FundusBinaryModel(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    logger.info(f"Training Stage 1 Fundus Detector on {len(dataset)} samples for {epochs} epochs...")

    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += int((preds == labels).sum().item())
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        logger.info(f"Fundus Detector Epoch [{epoch:02d}/{epochs:02d}] - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc*100:.2f}%")

    models_dir = cfg.output_dirs["models"]
    ensure_dirs([models_dir])
    save_path = os.path.join(models_dir, "fundus_detector.pth")
    torch.save(model.state_dict(), save_path)
    logger.info(f"Saved trained Stage 1 Fundus Detector checkpoint to: {save_path}")

    return save_path

if __name__ == "__main__":
    train_fundus_detector()
