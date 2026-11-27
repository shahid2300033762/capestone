import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from typing import Callable, Optional, Tuple

class RetinalDRDataset(Dataset):
    """PyTorch Dataset for Retinal Diabetic Retinopathy Fundus Images."""

    def __init__(self, csv_file: str, transform: Optional[Callable] = None):
        """
        Args:
            csv_file (str): Path to split CSV file (train.csv, validation.csv, test.csv).
            transform (Callable, optional): Image transformation pipeline.
        """
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Split CSV file not found: {csv_file}")

        self.df = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        label = int(row["diagnosis"])

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found at path: {img_path}")

        try:
            image = Image.open(img_path)
            if image.mode != "RGB":
                image = image.convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Error loading image {img_path}: {e}")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
