import os
from src.train import train_model
from src.evaluate import evaluate_model_on_test, compare_models
from src.config import load_config
from src.utils import load_json

if __name__ == "__main__":
    cfg = load_config()
    print("\nTraining ResNet18 Baseline...")
    
    # Train 1 epoch for fast baseline comparison
    save_path = train_model(model_name="resnet18", save_filename="baseline_resnet18.pth")
    
    # Evaluate ResNet18 baseline
    baseline_metrics = evaluate_model_on_test(save_path, model_name="resnet18")
    
    # Load primary EfficientNet-B0 metrics
    primary_metrics_path = os.path.join(cfg.output_dirs["outputs"], "test_metrics.json")
    if os.path.exists(primary_metrics_path):
        primary_metrics = load_json(primary_metrics_path)
        compare_models(primary_metrics, baseline_metrics, cfg.output_dirs["outputs"])
