import os
import sys
import argparse
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from typing import Dict, Any

from src.config import load_config
from src.utils import set_seed, get_device, ensure_dirs, save_json, export_experiment_config, get_logger
from src.preprocessing import get_train_transforms, get_val_test_transforms
from src.dataset import RetinalDRDataset
from src.model import build_model, calculate_train_class_weights
from src.loss import FocalLoss

logger = get_logger("Training")

def train_one_epoch(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device, max_batches: int = None):
    """Run one epoch of training."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    for batch_idx, (images, targets) in enumerate(tqdm(dataloader, desc="Training Batch", leave=False)):
        if max_batches and batch_idx >= max_batches:
            break

        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    total_samples = len(all_targets)
    epoch_loss = running_loss / total_samples if total_samples > 0 else 0.0
    epoch_acc = accuracy_score(all_targets, all_preds) if total_samples > 0 else 0.0
    return epoch_loss, epoch_acc

def evaluate_val(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, device: torch.device, max_batches: int = None):
    """Evaluate model on validation set."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(dataloader):
            if max_batches and batch_idx >= max_batches:
                break
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    total_samples = len(all_targets)
    val_loss = running_loss / total_samples if total_samples > 0 else 0.0
    val_acc = accuracy_score(all_targets, all_preds) if total_samples > 0 else 0.0

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )

    return val_loss, val_acc, precision, recall, f1

def plot_training_history(history_df: pd.DataFrame, output_dir: str, prefix: str = ""):
    """Generate and save training progress curves."""
    ensure_dirs([output_dir])
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", color="#1f77b4", linewidth=2)
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss", color="#ff7f0e", linewidth=2)
    plt.title("Training & Validation Loss", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.normpath(os.path.join(output_dir, f"{prefix}loss_curve.png")), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_acc"], label="Train Accuracy", color="#2ca02c", linewidth=2)
    plt.plot(history_df["epoch"], history_df["val_acc"], label="Validation Accuracy", color="#d62728", linewidth=2)
    plt.title("Training & Validation Accuracy", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.normpath(os.path.join(output_dir, f"{prefix}accuracy_curve.png")), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["val_macro_f1"], label="Validation Macro F1", color="#9467bd", linewidth=2)
    plt.title("Validation Macro F1 Score", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.normpath(os.path.join(output_dir, f"{prefix}f1_curve.png")), dpi=300)
    plt.close()


def train_model_advanced(
    model_name: str = "efficientnet_b0",
    save_filename: str = "best_model.pth",
    config_path: str = "config.yaml",
    epochs: int = 15,
    patience: int = 5,
    lr_head: float = 1e-4,
    lr_backbone: float = 1e-5,
    two_stage: bool = True,
    warmup_epochs: int = 3,
    loss_type: str = "focal_loss",
    label_smoothing: float = 0.05,
    image_size: int = 288,
    enhanced_aug: bool = True,
    use_ben_graham: bool = True,
    sanity_check: bool = False,
    artifact_tag: str = ""
) -> Dict[str, Any]:
    """Advanced model training pipeline with multi-stage fine-tuning and Focal Loss."""
    cfg = load_config(config_path)
    set_seed(cfg.seed)
    device = get_device()

    if sanity_check:
        print("\n[SANITY CHECK MODE]")
        save_filename = "sanity_check_model.pth"
        epochs = 1
        max_batches = 2
    else:
        max_batches = None

    train_csv = os.path.join(cfg.output_dirs["data_splits"], "train.csv")
    val_csv = os.path.join(cfg.output_dirs["data_splits"], "validation.csv")

    if not os.path.exists(train_csv) or not os.path.exists(val_csv):
        raise FileNotFoundError("Split CSVs not found! Run src/create_splits.py first.")

    train_dataset = RetinalDRDataset(csv_file=train_csv, transform=get_train_transforms(image_size, enhanced=enhanced_aug, use_ben_graham=use_ben_graham))
    val_dataset = RetinalDRDataset(csv_file=val_csv, transform=get_val_test_transforms(image_size, use_ben_graham=use_ben_graham))

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0)


    class_weights = calculate_train_class_weights(train_csv, num_classes=cfg.num_classes, device=device)

    # Build Loss Function
    if loss_type == "focal_loss":
        criterion = FocalLoss(alpha=class_weights, gamma=2.0, label_smoothing=label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    # Build Model
    model = build_model(
        model_name=model_name,
        num_classes=cfg.num_classes,
        pretrained=True,
        dropout_rate=cfg.dropout_rate
    ).to(device)

    # Two-Stage Fine-Tuning Setup
    if two_stage and hasattr(model, "freeze_backbone"):
        logger.info(f"Stage 1: Freezing backbone for {warmup_epochs} warmup epochs...")
        model.freeze_backbone()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr_head,
            weight_decay=cfg.weight_decay
        )
    else:
        if hasattr(model, "get_parameter_groups"):
            param_groups = model.get_parameter_groups(lr_backbone=lr_backbone, lr_head=lr_head)
            optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=cfg.weight_decay)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_val_f1 = 0.0
    best_val_acc = 0.0
    best_val_loss = float("inf")
    patience_counter = 0
    history = []

    models_dir = cfg.output_dirs["models"]
    plots_dir = cfg.output_dirs["plots"]
    outputs_dir = cfg.output_dirs["outputs"]
    ensure_dirs([models_dir, plots_dir, outputs_dir])

    best_model_save_path = os.path.join(models_dir, save_filename)
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # Check for Stage 2 Unfreezing
        if two_stage and epoch == (warmup_epochs + 1) and hasattr(model, "unfreeze_backbone"):
            logger.info("Stage 2: Unfreezing backbone for differential fine-tuning...")
            model.unfreeze_backbone()
            param_groups = model.get_parameter_groups(lr_backbone=lr_backbone, lr_head=lr_head)
            optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, max_batches=max_batches)
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate_val(model, val_loader, criterion, device, max_batches=max_batches)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_f1)

        epoch_time = time.time() - epoch_start

        logger.info(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({epoch_time:.1f}s) - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%, Val Macro F1: {val_f1:.4f} | LR: {current_lr:.6f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "val_precision": val_prec,
            "val_recall": val_rec,
            "val_macro_f1": val_f1,
            "learning_rate": current_lr
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_save_path)
            logger.info(f"--> Saved best model checkpoint (Val Macro F1: {val_f1:.4f}) -> {best_model_save_path}")
        else:
            patience_counter += 1
            logger.info(f"Patience counter: {patience_counter}/{patience}")

        if not sanity_check and patience_counter >= patience:
            logger.info(f"Early stopping triggered at epoch {epoch}!")
            break

    total_duration = time.time() - start_time

    history_df = pd.DataFrame(history)
    plot_prefix = f"{model_name}_{artifact_tag}_" if artifact_tag else f"{model_name}_"
    plot_training_history(history_df, plots_dir, prefix=plot_prefix)

    return {
        "model_name": model_name,
        "best_model_path": best_model_save_path,
        "best_val_macro_f1": float(best_val_f1),
        "best_val_acc": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "epochs_completed": len(history),
        "total_duration_sec": float(total_duration),
        "history": history
    }

if __name__ == "__main__":
    train_model_advanced()
