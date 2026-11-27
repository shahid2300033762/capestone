import os
import torch
import numpy as np
from PIL import Image
from typing import Union, Dict, Any

from src.config import load_config
from src.utils import get_device, get_logger
from src.preprocessing import preprocess_image_for_inference, is_retinal_fundus_image, validate_fundus_image
from src.model import build_model
from src.gradcam import generate_gradcam_overlay

logger = get_logger("Prediction")

_LOADED_MODEL = None
_LOADED_MODEL_PATH = None

def get_or_load_model(model_path: str, model_name: str = "efficientnet_b0", num_classes: int = 5, device: torch.device = None):
    """Singleton model cache loader to prevent reloading model on every inference request."""
    global _LOADED_MODEL, _LOADED_MODEL_PATH

    if device is None:
        device = get_device()

    if _LOADED_MODEL is not None and _LOADED_MODEL_PATH == model_path:
        return _LOADED_MODEL

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weight file not found at: {model_path}")

    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    _LOADED_MODEL = model
    _LOADED_MODEL_PATH = model_path
    logger.info(f"Successfully loaded and cached model weights from: {model_path}")
    return _LOADED_MODEL

def predict_image(
    image_input: Union[str, Image.Image],
    model_path: str = None,
    model_name: str = "efficientnet_b0",
    config_path: str = "config.yaml",
    generate_gradcam: bool = True
) -> Dict[str, Any]:
    """
    Perform 5-class Diabetic Retinopathy prediction and optional Grad-CAM visual explainability.

    Returns:
        dict containing:
          - predicted_class (str)
          - class_id (int)
          - confidence (float 0.0 to 1.0)
          - probabilities (dict of class_name: prob)
          - gradcam_overlay (np.ndarray or None)
          - gradcam_heatmap (np.ndarray or None)
          - original_rgb (np.ndarray or None)
    """
    cfg = load_config(config_path)
    device = get_device()

    if model_path is None:
        model_path = os.path.join(cfg.output_dirs["models"], "best_model.pth")

    if not os.path.exists(model_path):
        return {
            "status": "ERROR",
            "message": f"Trained model not found at '{model_path}'. Please train the model first before running inference."
        }

    # Load PIL image
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Input image file not found: {image_input}")
        try:
            pil_image = Image.open(image_input)
        except Exception as e:
            raise ValueError(f"Could not open image file: {e}")
    elif isinstance(image_input, Image.Image):
        pil_image = image_input
    else:
        raise TypeError(f"Invalid input type: {type(image_input)}. Expected path string or PIL Image.")

    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Stage 1: Fundus Image Validation & Quality Gate
    validation_gate = validate_fundus_image(pil_image)
    if not validation_gate["is_valid"]:
        return {
            "status": "INVALID_INPUT",
            "status_code": validation_gate["status_code"],
            "message": validation_gate["user_message"],
            "reason": validation_gate["reason"],
            "predicted_class": None,
            "class_id": None,
            "confidence": None,
            "probabilities": None,
            "gradcam_overlay": None,
            "gradcam_heatmap": None,
            "original_rgb": None
        }

    # Load model
    model = get_or_load_model(model_path, model_name=model_name, num_classes=cfg.num_classes, device=device)

    # Preprocess
    use_ben_graham = getattr(cfg, "use_ben_graham", True)
    input_tensor = preprocess_image_for_inference(pil_image, image_size=cfg.image_size, use_ben_graham=use_ben_graham).to(device)

    # Forward pass with optional TTA
    with torch.no_grad():
        logits = model(input_tensor)
        probs_tensor = torch.softmax(logits, dim=1)

        # Multi-view TTA (horizontal & vertical flips)
        input_hflip = torch.flip(input_tensor, dims=[3])
        input_vflip = torch.flip(input_tensor, dims=[2])
        probs_hflip = torch.softmax(model(input_hflip), dim=1)
        probs_vflip = torch.softmax(model(input_vflip), dim=1)
        probs_tensor = ((probs_tensor + probs_hflip + probs_vflip) / 3.0)[0]

        class_id = int(torch.argmax(probs_tensor).item())
        confidence = float(probs_tensor[class_id].item())

    probabilities = {}
    for idx, name in cfg.class_names.items():
        probabilities[name] = float(probs_tensor[idx].item())


    predicted_class_name = cfg.class_names[class_id]

    result = {
        "status": "SUCCESS",
        "predicted_class": predicted_class_name,
        "class_id": class_id,
        "confidence": confidence,
        "probabilities": probabilities,
        "gradcam_overlay": None,
        "gradcam_heatmap": None,
        "original_rgb": None
    }

    # Optional Grad-CAM generation
    if generate_gradcam:
        try:
            rgb_orig, cam_map, overlay = generate_gradcam_overlay(
                model=model,
                model_name=model_name,
                pil_image=pil_image,
                target_class_id=class_id,
                image_size=cfg.image_size,
                device=device
            )
            result["original_rgb"] = rgb_orig
            result["gradcam_heatmap"] = cam_map
            result["gradcam_overlay"] = overlay
        except Exception as e:
            logger.warning(f"Grad-CAM generation failed: {e}")

    return result

if __name__ == "__main__":
    import sys
    cfg = load_config()
    model_path = os.path.join(cfg.output_dirs["models"], "best_model.pth")
    test_csv = os.path.join(cfg.output_dirs["data_splits"], "test.csv")

    if os.path.exists(model_path) and os.path.exists(test_csv):
        import pandas as pd
        df = pd.read_csv(test_csv)
        sample_row = df.iloc[0]
        res = predict_image(sample_row["image_path"], model_path=model_path)
        print("\nPrediction Output:")
        print(f"Predicted Class: {res['predicted_class']} (ID: {res['class_id']})")
        print(f"Confidence: {res['confidence']*100:.2f}%")
        print("Probabilities:", res["probabilities"])
    else:
        print("Model or test split not available yet.")
