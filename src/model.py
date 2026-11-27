import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import (
    EfficientNet_B0_Weights, EfficientNet_B2_Weights,
    EfficientNet_V2_S_Weights, ConvNeXt_Tiny_Weights, ResNet18_Weights
)
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight
from typing import Dict, List, Tuple

class EfficientNetDRModel(nn.Module):
    """EfficientNet-B0 for 5-class Diabetic Retinopathy Classification."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout_rate: float = 0.3):
        super(EfficientNetDRModel, self).__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def freeze_backbone(self) -> None:
        """Freeze all parameters in the EfficientNet backbone feature extractor."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        print("EfficientNet-B0 backbone features frozen.")

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters in the EfficientNet backbone."""
        for param in self.backbone.features.parameters():
            param.requires_grad = True
        print("EfficientNet-B0 backbone features unfrozen.")

    def get_parameter_groups(self, lr_backbone: float = 1e-5, lr_head: float = 1e-4) -> List[Dict]:
        """Return parameter groups for differential learning rates."""
        return [
            {"params": self.backbone.features.parameters(), "lr": lr_backbone},
            {"params": self.backbone.classifier.parameters(), "lr": lr_head}
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

class EfficientNetB2DRModel(nn.Module):
    """EfficientNet-B2 for 5-class Diabetic Retinopathy Classification."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout_rate: float = 0.3):
        super(EfficientNetB2DRModel, self).__init__()
        weights = EfficientNet_B2_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b2(weights=weights)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def freeze_backbone(self) -> None:
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        print("EfficientNet-B2 backbone features frozen.")

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.features.parameters():
            param.requires_grad = True
        print("EfficientNet-B2 backbone features unfrozen.")

    def get_parameter_groups(self, lr_backbone: float = 1e-5, lr_head: float = 1e-4) -> List[Dict]:
        return [
            {"params": self.backbone.features.parameters(), "lr": lr_backbone},
            {"params": self.backbone.classifier.parameters(), "lr": lr_head}
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

class EfficientNetV2SDRModel(nn.Module):
    """EfficientNetV2-Small for 5-class Diabetic Retinopathy Classification."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout_rate: float = 0.3):
        super(EfficientNetV2SDRModel, self).__init__()
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_v2_s(weights=weights)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def freeze_backbone(self) -> None:
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        print("EfficientNetV2-S backbone features frozen.")

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.features.parameters():
            param.requires_grad = True
        print("EfficientNetV2-S backbone features unfrozen.")

    def get_parameter_groups(self, lr_backbone: float = 1e-5, lr_head: float = 1e-4) -> List[Dict]:
        return [
            {"params": self.backbone.features.parameters(), "lr": lr_backbone},
            {"params": self.backbone.classifier.parameters(), "lr": lr_head}
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

class ConvNeXtTinyDRModel(nn.Module):
    """ConvNeXt-Tiny for 5-class Diabetic Retinopathy Classification."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout_rate: float = 0.3):
        super(ConvNeXtTinyDRModel, self).__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.backbone = models.convnext_tiny(weights=weights)

        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def freeze_backbone(self) -> None:
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        print("ConvNeXt-Tiny backbone features frozen.")

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.features.parameters():
            param.requires_grad = True
        print("ConvNeXt-Tiny backbone features unfrozen.")

    def get_parameter_groups(self, lr_backbone: float = 1e-5, lr_head: float = 1e-4) -> List[Dict]:
        return [
            {"params": self.backbone.features.parameters(), "lr": lr_backbone},
            {"params": self.backbone.classifier.parameters(), "lr": lr_head}
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

class ResNet18DRModel(nn.Module):
    """ResNet18 baseline for 5-class Diabetic Retinopathy Classification."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout_rate: float = 0.3):
        super(ResNet18DRModel, self).__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def freeze_backbone(self) -> None:
        """Freeze ResNet feature layers."""
        for name, param in self.backbone.named_parameters():
            if "fc" not in name:
                param.requires_grad = False
        print("ResNet18 backbone features frozen.")

    def unfreeze_backbone(self) -> None:
        """Unfreeze ResNet feature layers."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("ResNet18 backbone features unfrozen.")

    def get_parameter_groups(self, lr_backbone: float = 1e-5, lr_head: float = 1e-4) -> List[Dict]:
        """Return parameter groups for differential learning rates."""
        backbone_params = [p for n, p in self.backbone.named_parameters() if "fc" not in n]
        head_params = list(self.backbone.fc.parameters())
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head}
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

def build_model(model_name: str = "efficientnet_b0", num_classes: int = 5, pretrained: bool = True, dropout_rate: float = 0.3) -> nn.Module:
    """Factory builder for model architectures."""
    model_name_clean = model_name.lower().replace("-", "_")
    if model_name_clean in ["efficientnet_v2_s", "efficientnet_v2", "efficientnetv2"]:
        return EfficientNetV2SDRModel(num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate)
    elif model_name_clean in ["efficientnet_b2", "efficientnetb2"]:
        return EfficientNetB2DRModel(num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate)
    elif "convnext" in model_name_clean:
        return ConvNeXtTinyDRModel(num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate)
    elif "resnet" in model_name_clean:
        return ResNet18DRModel(num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate)
    elif "efficientnet" in model_name_clean:
        return EfficientNetDRModel(num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate)
    else:
        raise ValueError(f"Unsupported model architecture: {model_name}")


def calculate_train_class_weights(train_csv: str, num_classes: int = 5, device: torch.device = None) -> torch.Tensor:
    """Calculate balanced class weights strictly from the training dataset split."""
    df = pd.read_csv(train_csv)
    labels = df["diagnosis"].values

    classes = np.arange(num_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    weights_tensor = torch.tensor(weights, dtype=torch.float32)

    if device:
        weights_tensor = weights_tensor.to(device)

    print(f"Calculated Training Set Class Weights: {weights_tensor.cpu().numpy().round(4).tolist()}")
    return weights_tensor
