import os
import torch
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.config import load_config
from src.utils import get_device, ensure_dirs, get_logger
from src.preprocessing import get_val_test_transforms
from src.model import build_model

logger = get_logger("GradCAM")

def get_target_layer(model: torch.nn.Module, model_name: str):
    """
    Robustly locate and return the final spatial convolutional feature layer for Grad-CAM.
    Checks model backbone structure and falls back to last Conv2d if needed.
    """
    model_name_clean = model_name.lower().replace("-", "_")

    if "efficientnet" in model_name_clean:
        if hasattr(model, "backbone") and hasattr(model.backbone, "features"):
            target = model.backbone.features[-1]
            logger.info(f"Grad-CAM Target Layer for EfficientNet: {target.__class__.__name__}")
            return [target]
    elif "resnet" in model_name_clean:
        if hasattr(model, "backbone") and hasattr(model.backbone, "layer4"):
            target = model.backbone.layer4[-1]
            logger.info(f"Grad-CAM Target Layer for ResNet: {target.__class__.__name__}")
            return [target]

    # Automatic fallback: find the last Conv2d layer in the model
    conv_layers = [module for module in model.modules() if isinstance(module, torch.nn.Conv2d)]
    if conv_layers:
        target = conv_layers[-1]
        logger.info(f"Grad-CAM Fallback Target Layer: {target.__class__.__name__}")
        return [target]

    raise ValueError(f"Could not locate a valid spatial convolutional layer in {model_name}")

def generate_gradcam_overlay(
    model: torch.nn.Module,
    model_name: str,
    pil_image: Image.Image,
    target_class_id: int = None,
    image_size: int = 224,
    device: torch.device = None
):
    """
    Generate validated Grad-CAM heatmap overlay for a PIL image.

    Validates:
      - Target layer exists
      - Heatmap has valid spatial dimensions (224x224)
      - Overlay correctly aligns with original RGB image
    """
    if device is None:
        device = get_device()

    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    resized_pil = pil_image.resize((image_size, image_size))
    rgb_original = np.array(resized_pil, dtype=np.float32) / 255.0

    transform = get_val_test_transforms(image_size=image_size)
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    model.eval()
    model.to(device)

    target_layers = get_target_layer(model, model_name)
    cam = GradCAM(model=model, target_layers=target_layers)

    targets = [ClassifierOutputTarget(target_class_id)] if target_class_id is not None else None

    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]

    # Validation checks
    assert grayscale_cam.shape == (image_size, image_size), f"Grad-CAM heatmap shape mismatch: {grayscale_cam.shape}"
    assert not np.isnan(grayscale_cam).any(), "Grad-CAM heatmap contains NaN values"

    visualization = show_cam_on_image(rgb_original, grayscale_cam, use_rgb=True)

    assert visualization.shape == (image_size, image_size, 3), f"Overlay shape mismatch: {visualization.shape}"

    return rgb_original, grayscale_cam, visualization

def generate_gradcam_samples(model_path: str, model_name: str = "efficientnet_b0", num_samples: int = 5, config_path: str = "config.yaml"):
    """Generate and save Grad-CAM visualization samples for test set images."""
    cfg = load_config(config_path)
    device = get_device()
    output_dir = cfg.output_dirs["gradcam"]
    ensure_dirs([output_dir])

    test_csv = os.path.join(cfg.output_dirs["data_splits"], "test.csv")
    if not os.path.exists(test_csv):
        logger.warning("Test CSV split not found. Skipping Grad-CAM sample generation.")
        return

    import pandas as pd
    test_df = pd.read_csv(test_csv)
    sample_df = test_df.sample(n=min(num_samples, len(test_df)), random_state=cfg.seed)

    model = build_model(model_name=model_name, num_classes=cfg.num_classes, pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print("\n============================================================")
    print("           GENERATING GRAD-CAM SAMPLE OVERLAYS             ")
    print("============================================================\n")

    for idx, row in sample_df.iterrows():
        img_path = row["image_path"]
        true_label = int(row["diagnosis"])
        img_id = row["image_id"]

        if not os.path.exists(img_path):
            continue

        pil_img = Image.open(img_path)
        rgb_orig, cam_map, overlay = generate_gradcam_overlay(
            model=model,
            model_name=model_name,
            pil_image=pil_img,
            target_class_id=true_label,
            image_size=cfg.image_size,
            device=device
        )

        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(rgb_orig)
        axes[0].set_title("Original Image", fontsize=11, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(cam_map, cmap="jet")
        axes[1].set_title(f"Grad-CAM Heatmap\n(Target: Class {true_label})", fontsize=11, fontweight="bold")
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title("Overlay Visual", fontsize=11, fontweight="bold")
        axes[2].axis("off")

        plt.suptitle(f"Grad-CAM Explainability Sample - ID: {img_id}", fontsize=13, fontweight="bold", y=0.98)
        plt.tight_layout()

        save_file = os.path.join(output_dir, f"gradcam_sample_{img_id}.png")
        plt.savefig(save_file, dpi=300)
        plt.close()
        logger.info(f"Saved Grad-CAM sample: {save_file}")

if __name__ == "__main__":
    cfg = load_config()
    model_path = os.path.join(cfg.output_dirs["models"], "best_model.pth")
    if os.path.exists(model_path):
        generate_gradcam_samples(model_path, model_name=cfg.primary_model)
