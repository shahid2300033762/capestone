import os
import pandas as pd
import numpy as np
import torch
import shutil

from src.config import load_config
from src.utils import ensure_dirs, save_json, get_logger
from src.train import train_model_advanced
from src.evaluate import evaluate_model_on_test, compare_models

logger = get_logger("ExperimentRunner")

def run_experiment_campaign(config_path: str = "config.yaml"):
    """
    Run controlled experiment campaign on the Validation set to select the optimal model.
    Saves outputs/experiments/experiment_comparison.csv and promotes champion to models/best_model.pth.
    """
    cfg = load_config(config_path)
    exp_dir = os.path.join(cfg.output_dirs["outputs"], "experiments")
    ensure_dirs([exp_dir])

    print("\n============================================================")
    print("      RETINAGUARD AI — CONTROLLED EXPERIMENT CAMPAIGN       ")
    print("============================================================\n")

    experiments = [
        {
            "exp_id": "EXP_04",
            "name": "EfficientNet-B0 Baseline (224x224, Focal Loss)",
            "model_name": "efficientnet_b0",
            "save_filename": "exp4_focal_ls.pth",
            "epochs": 8,
            "patience": 4,
            "two_stage": True,
            "warmup_epochs": 2,
            "loss_type": "focal_loss",
            "label_smoothing": 0.05,
            "image_size": 224,
            "use_ben_graham": False,
            "enhanced_aug": True,
            "lr_head": 1e-4,
            "lr_backbone": 1e-5
        },
        {
            "exp_id": "EXP_05",
            "name": "EfficientNet-B0 + Ben Graham + 288x288",
            "model_name": "efficientnet_b0",
            "save_filename": "exp5_effb0_bengraham.pth",
            "epochs": 8,
            "patience": 4,
            "two_stage": True,
            "warmup_epochs": 2,
            "loss_type": "focal_loss",
            "label_smoothing": 0.05,
            "image_size": 288,
            "use_ben_graham": True,
            "enhanced_aug": True,
            "lr_head": 1e-4,
            "lr_backbone": 1e-5
        },
        {
            "exp_id": "EXP_06",
            "name": "EfficientNet-B2 + Ben Graham + 288x288",
            "model_name": "efficientnet_b2",
            "save_filename": "exp6_effb2_bengraham.pth",
            "epochs": 8,
            "patience": 4,
            "two_stage": True,
            "warmup_epochs": 2,
            "loss_type": "focal_loss",
            "label_smoothing": 0.05,
            "image_size": 288,
            "use_ben_graham": True,
            "enhanced_aug": True,
            "lr_head": 1e-4,
            "lr_backbone": 1e-5
        },
        {
            "exp_id": "EXP_07",
            "name": "EfficientNetV2-S + Ben Graham + 288x288",
            "model_name": "efficientnet_v2_s",
            "save_filename": "exp7_effv2_bengraham.pth",
            "epochs": 8,
            "patience": 4,
            "two_stage": True,
            "warmup_epochs": 2,
            "loss_type": "focal_loss",
            "label_smoothing": 0.05,
            "image_size": 288,
            "use_ben_graham": True,
            "enhanced_aug": True,
            "lr_head": 1e-4,
            "lr_backbone": 1e-5
        },
        {
            "exp_id": "EXP_08",
            "name": "ConvNeXt-Tiny + Ben Graham + 288x288",
            "model_name": "convnext_tiny",
            "save_filename": "exp8_convnext_bengraham.pth",
            "epochs": 8,
            "patience": 4,
            "two_stage": True,
            "warmup_epochs": 2,
            "loss_type": "focal_loss",
            "label_smoothing": 0.05,
            "image_size": 288,
            "use_ben_graham": True,
            "enhanced_aug": True,
            "lr_head": 1e-4,
            "lr_backbone": 1e-5
        }
    ]

    results = []
    best_exp = None
    best_val_f1 = -1.0

    for exp in experiments:
        logger.info(f"=== Running {exp['exp_id']}: {exp['name']} ===")

        res = train_model_advanced(
            model_name=exp.get("model_name", "efficientnet_b0"),
            save_filename=exp["save_filename"],
            config_path=config_path,
            epochs=exp.get("epochs", 8),
            patience=exp.get("patience", 4),
            lr_head=exp.get("lr_head", 1e-4),
            lr_backbone=exp.get("lr_backbone", 1e-5),
            two_stage=exp.get("two_stage", True),
            warmup_epochs=exp.get("warmup_epochs", 2),
            loss_type=exp.get("loss_type", "focal_loss"),
            label_smoothing=exp.get("label_smoothing", 0.05),
            image_size=exp.get("image_size", 288),
            use_ben_graham=exp.get("use_ben_graham", True),
            enhanced_aug=exp.get("enhanced_aug", True)
        )

        val_f1 = res["best_val_macro_f1"]
        val_acc = res["best_val_acc"]

        exp_result = {
            "exp_id": exp["exp_id"],
            "name": exp["name"],
            "model_name": exp.get("model_name", "efficientnet_b0"),
            "image_size": exp["image_size"],
            "use_ben_graham": exp.get("use_ben_graham", True),
            "loss_type": exp["loss_type"],
            "epochs_completed": res["epochs_completed"],
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "checkpoint_path": res["best_model_path"]
        }
        results.append(exp_result)

        logger.info(f"[{exp['exp_id']}] Val Accuracy: {val_acc*100:.2f}%, Val Macro F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_exp = exp_result

    # Save experiment comparison CSV
    comp_df = pd.DataFrame(results)
    csv_path = os.path.join(exp_dir, "experiment_comparison.csv")
    comp_df.to_csv(csv_path, index=False)
    logger.info(f"Saved experiment comparison table: {csv_path}")

    print("\n============================================================")
    print("               EXPERIMENT CAMPAIGN RESULTS                  ")
    print("============================================================")
    print(comp_df[["exp_id", "name", "model_name", "val_accuracy", "val_macro_f1", "epochs_completed"]])

    logger.info(f"🏆 WINNING EXPERIMENT: {best_exp['exp_id']} ({best_exp['name']}) with Val Macro F1 = {best_exp['val_macro_f1']:.4f}")

    # Promote champion model checkpoint
    best_model_path = os.path.join(cfg.output_dirs["models"], "best_model.pth")
    champion_src = best_exp["checkpoint_path"]

    shutil.copyfile(champion_src, best_model_path)
    logger.info(f"Promoted champion checkpoint ({champion_src}) -> {best_model_path}")

    # Update model metadata
    from datetime import datetime
    metadata = {
        "model_name": best_exp["model_name"],
        "champion_experiment": best_exp["exp_id"],
        "experiment_name": best_exp["name"],
        "num_classes": cfg.num_classes,
        "class_mapping": cfg.class_names,
        "image_size": best_exp["image_size"],
        "use_ben_graham": best_exp["use_ben_graham"],
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225]
        },
        "seed": cfg.seed,
        "checkpoint_path": best_model_path,
        "model_version": "3.0.0_optimized",
        "training_datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_val_macro_f1": float(best_exp["val_macro_f1"]),
        "best_val_accuracy": float(best_exp["val_accuracy"])
    }
    save_json(metadata, os.path.join(cfg.output_dirs["models"], "model_metadata.json"))

    # Final Test Set Evaluation ONCE on isolated test set with TTA
    logger.info("Executing final evaluation ONCE on isolated test set with champion model...")
    test_metrics = evaluate_model_on_test(best_model_path, model_name=best_exp["model_name"], config_path=config_path, use_tta=True)

    # Compare champion model against ResNet18 baseline
    resnet_metrics_path = os.path.join(cfg.output_dirs["outputs"], "resnet18_metrics.json")
    if os.path.exists(resnet_metrics_path):
        from src.utils import load_json
        resnet_metrics = load_json(resnet_metrics_path)
        compare_models(test_metrics, resnet_metrics, cfg.output_dirs["outputs"])

    return test_metrics


if __name__ == "__main__":
    run_experiment_campaign()
