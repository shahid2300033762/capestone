import os
import random
import json
import logging
import numpy as np
import torch

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Optimize CPU multi-threading
    num_threads = min(8, os.cpu_count() or 4)
    torch.set_num_threads(num_threads)
    print(f"Random seed set to: {seed} | PyTorch CPU threads: {num_threads}")

def get_device() -> torch.device:
    """Automatically detect CUDA GPU or CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")
    return device

def ensure_dirs(dir_paths: list) -> None:
    """Ensure list of directory paths exist."""
    for path in dir_paths:
        os.makedirs(path, exist_ok=True)

def save_json(data: dict, file_path: str, indent: int = 4) -> None:
    """Save dictionary to JSON file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)
    print(f"Saved JSON report: {file_path}")

def export_experiment_config(cfg_obj, class_weights: list = None, output_path: str = "outputs/experiment_config.yaml") -> None:
    """Save exact experiment configuration and environment details to YAML."""
    import yaml
    import torchvision

    cuda_available = torch.cuda.is_available()
    cuda_version = torch.version.cuda if cuda_available else None
    device_str = "CUDA" if cuda_available else "CPU"

    exp_config = {
        "dataset": {
            "path": cfg_obj.dataset_path,
            "image_dir": cfg_obj.image_dir,
            "labels_file": cfg_obj.labels_file,
            "image_size": cfg_obj.image_size,
            "num_classes": cfg_obj.num_classes,
            "normalization": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225]
            }
        },
        "split": {
            "train": cfg_obj.split_ratios["train"],
            "validation": cfg_obj.split_ratios["validation"],
            "test": cfg_obj.split_ratios["test"],
            "random_seed": cfg_obj.seed
        },
        "training": {
            "batch_size": cfg_obj.batch_size,
            "epochs": cfg_obj.epochs,
            "optimizer": "AdamW",
            "learning_rate": cfg_obj.learning_rate,
            "weight_decay": cfg_obj.weight_decay,
            "scheduler": "ReduceLROnPlateau",
            "scheduler_params": {
                "mode": "max",
                "factor": 0.5,
                "patience": 2
            },
            "early_stopping_patience": cfg_obj.patience,
            "random_seed": cfg_obj.seed
        },
        "class_imbalance": {
            "method": "Weighted Cross Entropy",
            "class_weights": class_weights if class_weights else [0.4059, 1.9792, 0.7333, 3.7970, 2.4763]
        },
        "model": {
            "primary": cfg_obj.primary_model,
            "baseline": cfg_obj.baseline_model,
            "pretrained": True,
            "dropout_rate": cfg_obj.dropout_rate
        },
        "environment": {
            "device": device_str,
            "pytorch_version": str(torch.__version__),
            "torchvision_version": str(torchvision.__version__),
            "cuda_available": cuda_available,
            "cuda_version": cuda_version
        }
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(exp_config, f, default_flow_style=False, sort_keys=False)
    print(f"Exported experiment configuration to: {output_path}")

def load_json(file_path: str) -> dict:
    """Load JSON file safely."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def get_logger(name: str = "RetinaGuard") -> logging.Logger:
    """Get standard configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(levelname)s] %(asctime)s - %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
