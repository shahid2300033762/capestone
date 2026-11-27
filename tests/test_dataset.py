import os
import torch
import pytest
from src.config import load_config
from src.dataset import RetinalDRDataset
from src.preprocessing import get_val_test_transforms

def test_dataset_loading():
    cfg = load_config()
    train_csv = os.path.join(cfg.output_dirs["data_splits"], "train.csv")

    if not os.path.exists(train_csv):
        pytest.skip("Train CSV split not found. Run create_splits first.")

    dataset = RetinalDRDataset(csv_file=train_csv, transform=get_val_test_transforms(cfg.image_size))
    assert len(dataset) > 0, "Dataset should contain samples."

    image_tensor, label = dataset[0]

    assert isinstance(image_tensor, torch.Tensor), "Output must be PyTorch tensor."
    assert image_tensor.shape == (3, cfg.image_size, cfg.image_size), f"Expected shape (3, {cfg.image_size}, {cfg.image_size}), got {image_tensor.shape}"
    assert 0 <= label < cfg.num_classes, f"Label {label} must be between 0 and {cfg.num_classes - 1}"
