import os
import torch
from PIL import Image
import numpy as np
import cv2
import pytest


from src.config import load_config
from src.predict import predict_image
from src.gradcam import generate_gradcam_overlay, get_target_layer
from src.model import build_model

def test_prediction_output_structure():
    cfg = load_config()
    model_path = os.path.join(cfg.output_dirs["models"], "best_model.pth")

    if not os.path.exists(model_path):
        pytest.skip("Trained model best_model.pth not found. Train model first.")

    import cv2
    dummy_arr = np.zeros((288, 288, 3), dtype=np.uint8)
    cv2.circle(dummy_arr, (144, 144), 130, (200, 80, 20), -1)
    dummy_img = Image.fromarray(dummy_arr)
    res = predict_image(dummy_img, model_path=model_path, generate_gradcam=False)


    assert res["status"] == "SUCCESS"
    assert "predicted_class" in res
    assert 0 <= res["class_id"] < 5
    assert 0.0 <= res["confidence"] <= 1.0

    probs = res["probabilities"]
    assert len(probs) == 5
    prob_sum = sum(probs.values())
    assert pytest.approx(prob_sum, 1e-3) == 1.0

def test_gradcam_target_layer_validation():
    model_eff = build_model("efficientnet_b0", num_classes=5, pretrained=False)
    layers_eff = get_target_layer(model_eff, "efficientnet_b0")
    assert len(layers_eff) > 0
    assert isinstance(layers_eff[0], torch.nn.Module)

    model_res = build_model("resnet18", num_classes=5, pretrained=False)
    layers_res = get_target_layer(model_res, "resnet18")
    assert len(layers_res) > 0
    assert isinstance(layers_res[0], torch.nn.Module)

def test_gradcam_overlay_alignment():
    model = build_model("efficientnet_b0", num_classes=5, pretrained=False)
    dummy_arr = np.zeros((288, 288, 3), dtype=np.uint8)
    cv2.circle(dummy_arr, (144, 144), 130, (200, 80, 20), -1)
    dummy_img = Image.fromarray(dummy_arr)


    rgb_orig, cam_map, overlay = generate_gradcam_overlay(
        model=model,
        model_name="efficientnet_b0",
        pil_image=dummy_img,
        target_class_id=0,
        image_size=288,
        device=torch.device("cpu")
    )

    assert rgb_orig.shape == (288, 288, 3)
    assert cam_map.shape == (288, 288)
    assert overlay.shape == (288, 288, 3)
    assert not np.isnan(cam_map).any()

