import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import load_config
from src.utils import get_device, ensure_dirs, save_json, get_logger
from src.preprocessing import get_val_test_transforms
from src.dataset import RetinalDRDataset
from src.model import build_model

logger = get_logger("Evaluation")

def calculate_sensitivity_specificity(cm: np.ndarray, num_classes: int = 5):
    """
    Calculate One-vs-Rest Sensitivity (Recall), Specificity, Precision, F1, and Support for each class.
    
    Returns DataFrame with columns:
    class_id, class_name, sensitivity_recall, specificity, precision, f1_score, support
    """
    total_samples = cm.sum()
    metrics = []

    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total_samples - (tp + fp + fn)

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
        support = tp + fn

        metrics.append({
            "class_id": i,
            "sensitivity_recall": float(sensitivity),
            "specificity": float(specificity),
            "precision": float(precision),
            "f1_score": float(f1),
            "support": int(support)
        })

    return pd.DataFrame(metrics)

def evaluate_model_on_test(model_path: str, model_name: str = "efficientnet_b0", config_path: str = "config.yaml", use_tta: bool = True) -> dict:
    """Evaluate trained model on isolated test set with Sensitivity, Specificity, and TTA support."""
    cfg = load_config(config_path)
    device = get_device()

    print("\n============================================================")
    print(f"       EVALUATING MODEL ON ISOLATED TEST SET: {model_name.upper()} (TTA={'ON' if use_tta else 'OFF'}) ")
    print("============================================================\n")

    test_csv = os.path.join(cfg.output_dirs["data_splits"], "test.csv")
    if not os.path.exists(test_csv):
        raise FileNotFoundError("Test set CSV not found at data/splits/test.csv!")

    use_ben_graham = getattr(cfg, "use_ben_graham", True)
    test_dataset = RetinalDRDataset(csv_file=test_csv, transform=get_val_test_transforms(cfg.image_size, use_ben_graham=use_ben_graham))
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    # Load trained model
    model = build_model(model_name=model_name, num_classes=cfg.num_classes, pretrained=False).to(device)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model checkpoint not found at: {model_path}")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)

            if use_tta:
                outputs_hflip = model(torch.flip(images, dims=[3]))
                outputs_vflip = model(torch.flip(images, dims=[2]))
                probs_hflip = torch.softmax(outputs_hflip, dim=1)
                probs_vflip = torch.softmax(outputs_vflip, dim=1)
                probs = (probs + probs_hflip + probs_vflip) / 3.0

            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())
            all_probs.extend(probs.cpu().numpy())


    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    # Overall Metrics
    acc = float(accuracy_score(all_targets, all_preds))
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(all_targets, all_preds, average="macro", zero_division=0)
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(all_targets, all_preds, average="weighted", zero_division=0)

    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(cfg.num_classes)))

    # Per-Class Sensitivity and Specificity
    per_class_df = calculate_sensitivity_specificity(cm, num_classes=cfg.num_classes)
    per_class_df["class_name"] = [cfg.class_names[i] for i in per_class_df["class_id"]]

    # Reorder columns
    per_class_df = per_class_df[[
        "class_id", "class_name", "sensitivity_recall", "specificity", "precision", "f1_score", "support"
    ]]

    # Multiclass ROC-AUC (One-vs-Rest)
    try:
        macro_roc_auc = float(roc_auc_score(all_targets, all_probs, multi_class="ovr", average="macro"))
        weighted_roc_auc = float(roc_auc_score(all_targets, all_probs, multi_class="ovr", average="weighted"))
    except Exception as e:
        logger.warning(f"ROC-AUC calculation failed: {e}")
        macro_roc_auc = None
        weighted_roc_auc = None

    metrics_json = {
        "model_name": model_name,
        "model_path": model_path,
        "total_test_samples": len(all_targets),
        "overall_metrics": {
            "accuracy": acc,
            "macro_precision": float(macro_prec),
            "macro_recall": float(macro_rec),
            "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_prec),
            "weighted_recall": float(weighted_rec),
            "weighted_f1": float(weighted_f1),
            "macro_roc_auc": macro_roc_auc,
            "weighted_roc_auc": weighted_roc_auc
        },
        "per_class_metrics": per_class_df.to_dict(orient="records")
    }

    # Save outputs
    outputs_dir = cfg.output_dirs["outputs"]
    plots_dir = cfg.output_dirs["plots"]
    ensure_dirs([outputs_dir, plots_dir])

    if model_name == cfg.primary_model:
        save_json(metrics_json, os.path.join(outputs_dir, "test_metrics.json"))
        per_class_df.to_csv(os.path.join(outputs_dir, "per_class_metrics.csv"), index=False)
        per_class_df.to_csv(os.path.join(outputs_dir, "classification_report.csv"), index=False)
    else:
        save_json(metrics_json, os.path.join(outputs_dir, f"{model_name}_metrics.json"))
        per_class_df.to_csv(os.path.join(outputs_dir, f"per_class_metrics_{model_name}.csv"), index=False)

    # 1. Confusion Matrix Plot
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    class_names = [cfg.class_names[i] for i in range(cfg.num_classes)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title(f"Confusion Matrix ({model_name})", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title(f"Normalized Confusion Matrix ({model_name})", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    cm_plot_path = os.path.normpath(os.path.join(outputs_dir, "confusion_matrix.png" if model_name == cfg.primary_model else f"confusion_matrix_{model_name}.png"))
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()

    # 2. ROC Curves Plot
    if macro_roc_auc is not None:
        plt.figure(figsize=(9, 6))
        for i in range(cfg.num_classes):
            binary_targets = (all_targets == i).astype(int)
            class_probs = all_probs[:, i]
            fpr, tpr, _ = roc_curve(binary_targets, class_probs)
            auc_val = roc_auc_score(binary_targets, class_probs)
            plt.plot(fpr, tpr, label=f"Class {i} ({class_names[i]}) - AUC = {auc_val:.3f}", linewidth=2)

        plt.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.500)")
        plt.title(f"Multiclass ROC Curves - One-vs-Rest ({model_name})", fontsize=13, fontweight="bold")
        plt.xlabel("False Positive Rate (1 - Specificity)")
        plt.ylabel("True Positive Rate (Sensitivity)")
        plt.legend(loc="lower right")
        plt.tight_layout()
        roc_plot_path = os.path.normpath(os.path.join(plots_dir, "roc_curves.png" if model_name == cfg.primary_model else f"roc_curves_{model_name}.png"))
        plt.savefig(roc_plot_path, dpi=300)
        plt.close()


    print("\n------------------------------------------------------------")
    print(f"Test Set Evaluation Results for {model_name}:")
    print(f"  • Overall Accuracy:    {acc*100:.2f}%")
    print(f"  • Macro Precision:     {macro_prec*100:.2f}%")
    print(f"  • Macro Recall/Sens:   {macro_rec*100:.2f}%")
    print(f"  • Macro Specificity:   {per_class_df['specificity'].mean()*100:.2f}%")
    print(f"  • Macro F1-Score:      {macro_f1*100:.2f}%")
    print(f"  • Weighted F1-Score:   {weighted_f1*100:.2f}%")
    if macro_roc_auc:
        print(f"  • Macro ROC-AUC:       {macro_roc_auc:.4f}")
    print("------------------------------------------------------------\n")

    return metrics_json

def compare_models(primary_metrics: dict, baseline_metrics: dict, output_dir: str):
    """Generate model comparison table CSV and bar plot."""
    rows = [
        {
            "model": primary_metrics["model_name"],
            "accuracy": primary_metrics["overall_metrics"]["accuracy"],
            "macro_precision": primary_metrics["overall_metrics"]["macro_precision"],
            "macro_recall": primary_metrics["overall_metrics"]["macro_recall"],
            "macro_f1": primary_metrics["overall_metrics"]["macro_f1"],
            "weighted_f1": primary_metrics["overall_metrics"]["weighted_f1"],
            "macro_roc_auc": primary_metrics["overall_metrics"].get("macro_roc_auc")
        },
        {
            "model": baseline_metrics["model_name"],
            "accuracy": baseline_metrics["overall_metrics"]["accuracy"],
            "macro_precision": baseline_metrics["overall_metrics"]["macro_precision"],
            "macro_recall": baseline_metrics["overall_metrics"]["macro_recall"],
            "macro_f1": baseline_metrics["overall_metrics"]["macro_f1"],
            "weighted_f1": baseline_metrics["overall_metrics"]["weighted_f1"],
            "macro_roc_auc": baseline_metrics["overall_metrics"].get("macro_roc_auc")
        }
    ]
    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "model_comparison.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved model comparison table: {csv_path}")

    # Plot comparison
    plot_df = pd.melt(df, id_vars=["model"], value_vars=["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"], var_name="Metric", value_name="Score")

    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=plot_df, x="Metric", y="Score", hue="model", palette="muted")
    plt.title("Model Performance Comparison (EfficientNet-B0 vs ResNet18)", fontsize=13, fontweight="bold")
    plt.ylim(0, 1.05)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{h*100:.1f}%", (p.get_x() + p.get_width() / 2., h / 2), ha='center', va='center', fontsize=9, color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    cfg = load_config()
    model_path = os.path.join(cfg.output_dirs["models"], "best_model.pth")
    if os.path.exists(model_path):
        evaluate_model_on_test(model_path, model_name=cfg.primary_model)
