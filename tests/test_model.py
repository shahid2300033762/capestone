import torch
import pytest
from src.model import (
    build_model, EfficientNetDRModel, ResNet18DRModel,
    EfficientNetV2SDRModel, EfficientNetB2DRModel, ConvNeXtTinyDRModel
)

def test_efficientnet_model_shape():
    model = EfficientNetDRModel(num_classes=5, pretrained=False)
    dummy_input = torch.randn(2, 3, 288, 288)
    output = model(dummy_input)

    assert output.shape == (2, 5), f"Expected output shape (2, 5), got {output.shape}"

def test_resnet_model_shape():
    model = ResNet18DRModel(num_classes=5, pretrained=False)
    dummy_input = torch.randn(2, 3, 288, 288)
    output = model(dummy_input)

    assert output.shape == (2, 5), f"Expected output shape (2, 5), got {output.shape}"

def test_new_architectures_shapes():
    m_v2 = EfficientNetV2SDRModel(num_classes=5, pretrained=False)
    m_b2 = EfficientNetB2DRModel(num_classes=5, pretrained=False)
    m_cnx = ConvNeXtTinyDRModel(num_classes=5, pretrained=False)

    dummy_input = torch.randn(2, 3, 288, 288)
    assert m_v2(dummy_input).shape == (2, 5)
    assert m_b2(dummy_input).shape == (2, 5)
    assert m_cnx(dummy_input).shape == (2, 5)

def test_model_factory_builder():
    model_eff = build_model("efficientnet_b0", num_classes=5, pretrained=False)
    model_res = build_model("resnet18", num_classes=5, pretrained=False)
    model_v2 = build_model("efficientnet_v2_s", num_classes=5, pretrained=False)
    model_b2 = build_model("efficientnet_b2", num_classes=5, pretrained=False)
    model_cnx = build_model("convnext_tiny", num_classes=5, pretrained=False)

    assert isinstance(model_eff, EfficientNetDRModel)
    assert isinstance(model_res, ResNet18DRModel)
    assert isinstance(model_v2, EfficientNetV2SDRModel)
    assert isinstance(model_b2, EfficientNetB2DRModel)
    assert isinstance(model_cnx, ConvNeXtTinyDRModel)

