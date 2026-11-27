import os
import yaml
from dataclasses import dataclass
from typing import Dict, List, Any

@dataclass
class Config:
    raw_config: Dict[str, Any]

    @property
    def dataset_path(self) -> str:
        return os.path.abspath(self.raw_config["dataset"]["path"])

    @property
    def image_dir(self) -> str:
        return os.path.join(self.dataset_path, self.raw_config["dataset"]["image_dir"])

    @property
    def labels_file(self) -> str:
        return os.path.join(self.dataset_path, self.raw_config["dataset"]["labels_file"])

    @property
    def image_size(self) -> int:
        return self.raw_config["dataset"]["image_size"]

    @property
    def num_classes(self) -> int:
        return self.raw_config["dataset"]["num_classes"]

    @property
    def class_names(self) -> Dict[int, str]:
        # Convert keys to integers if parsed as strings
        return {int(k): str(v) for k, v in self.raw_config["dataset"]["class_names"].items()}

    @property
    def split_ratios(self) -> Dict[str, float]:
        return self.raw_config["split"]

    @property
    def seed(self) -> int:
        return self.raw_config["training"]["seed"]

    @property
    def batch_size(self) -> int:
        return self.raw_config["training"]["batch_size"]

    @property
    def epochs(self) -> int:
        return self.raw_config["training"]["epochs"]

    @property
    def learning_rate(self) -> float:
        return self.raw_config["training"]["learning_rate"]

    @property
    def weight_decay(self) -> float:
        return self.raw_config["training"]["weight_decay"]

    @property
    def patience(self) -> int:
        return self.raw_config["training"]["patience"]

    @property
    def primary_model(self) -> str:
        return self.raw_config["model"]["primary"]

    @property
    def baseline_model(self) -> str:
        return self.raw_config["model"]["baseline"]

    @property
    def dropout_rate(self) -> float:
        return self.raw_config["model"].get("dropout_rate", 0.3)

    @property
    def output_dirs(self) -> Dict[str, str]:
        return self.raw_config["output_dirs"]

def load_config(config_path: str = "config.yaml") -> Config:
    """Load config.yaml and return dataclass wrapper."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)
    return Config(raw_config=raw_cfg)
