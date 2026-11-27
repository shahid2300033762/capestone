import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from src.config import load_config
from src.utils import ensure_dirs, get_logger

logger = get_logger("EDA")

def run_eda(config_path: str = "config.yaml") -> None:
    """Perform Exploratory Data Analysis and generate plots."""
    cfg = load_config(config_path)
    eda_dir = cfg.output_dirs["eda"]
    ensure_dirs([eda_dir])

    print("\n============================================================")
    print("                EXPLORATORY DATA ANALYSIS                   ")
    print("============================================================\n")

    csv_path = cfg.labels_file
    image_dir = cfg.image_dir

    df = pd.read_csv(csv_path)
    id_col = "id_code" if "id_code" in df.columns else df.columns[0]
    label_col = "diagnosis" if "diagnosis" in df.columns else df.columns[1]

    # Map image paths
    all_image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        all_image_files.extend(glob.glob(os.path.join(image_dir, "**", ext), recursive=True))

    file_map = {os.path.basename(p): p for p in all_image_files}
    for p in all_image_files:
        file_map[os.path.splitext(os.path.basename(p))[0]] = p

    df["image_path"] = df[id_col].apply(
        lambda x: file_map.get(str(x), file_map.get(f"{x}.png", file_map.get(f"{x}.jpg", None)))
    )
    df["class_name"] = df[label_col].apply(lambda x: cfg.class_names.get(int(x), f"Class {x}"))

    # Filter out missing images if any
    valid_df = df.dropna(subset=["image_path"]).copy()
    logger.info(f"Total valid records for EDA: {len(valid_df)}")

    # Set styling
    sns.set_theme(style="whitegrid")
    palette = sns.color_palette("viridis", n_colors=cfg.num_classes)

    # 1. Class Distribution Bar Chart
    plt.figure(figsize=(10, 6))
    ax = sns.countplot(data=valid_df, x=label_col, palette=palette, hue=label_col, legend=False)
    plt.title("Diabetic Retinopathy Dataset - Class Distribution", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Severity Class (Diagnosis)", fontsize=12, fontweight="bold")
    plt.ylabel("Number of Retinal Fundus Images", fontsize=12, fontweight="bold")

    class_labels = [f"{k}: {cfg.class_names[k]}" for k in sorted(cfg.class_names.keys())]
    ax.set_xticks(range(cfg.num_classes))
    ax.set_xticklabels([cfg.class_names[i] for i in range(cfg.num_classes)], fontsize=10)

    total = len(valid_df)
    for p in ax.patches:
        height = p.get_height()
        pct = (height / total) * 100
        ax.annotate(f"{height:,}\n({pct:.1f}%)",
                    (p.get_x() + p.get_width() / 2., height / 2),
                    ha='center', va='center', fontsize=10, color='white', fontweight='bold')

    plt.tight_layout()
    dist_plot_path = os.path.join(eda_dir, "class_distribution.png")
    plt.savefig(dist_plot_path, dpi=300)
    plt.close()
    logger.info(f"Saved: {dist_plot_path}")

    # 2. Sample Image Grid (Random sample from each of the 5 classes)
    fig, axes = plt.subplots(cfg.num_classes, 5, figsize=(15, 3 * cfg.num_classes))
    fig.suptitle("Sample Retinal Fundus Images by Severity Level", fontsize=16, fontweight="bold", y=0.99)

    for c_id in range(cfg.num_classes):
        class_samples = valid_df[valid_df[label_col] == c_id]
        if len(class_samples) > 0:
            sampled = class_samples.sample(n=min(5, len(class_samples)), random_state=42)
            for idx, (_, row) in enumerate(sampled.iterrows()):
                ax = axes[c_id, idx]
                try:
                    img = Image.open(row["image_path"])
                    ax.imshow(img)
                except Exception as e:
                    ax.text(0.5, 0.5, "Error Loading", ha='center', va='center')
                ax.axis("off")
                if idx == 0:
                    ax.set_title(f"Class {c_id}: {cfg.class_names[c_id]}", fontsize=11, fontweight="bold", loc="left")

    plt.tight_layout()
    sample_plot_path = os.path.join(eda_dir, "sample_images.png")
    plt.savefig(sample_plot_path, dpi=300)
    plt.close()
    logger.info(f"Saved: {sample_plot_path}")

    # 3. Image Dimensions Analysis
    widths, heights = [], []
    sample_df = valid_df.sample(n=min(500, len(valid_df)), random_state=42)
    for _, row in sample_df.iterrows():
        try:
            with Image.open(row["image_path"]) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception:
            pass

    plt.figure(figsize=(9, 5))
    plt.scatter(widths, heights, alpha=0.6, color="#2b5c8f", edgecolors="w", s=70)
    plt.title("Sample Image Resolution Distribution (Width x Height)", fontsize=13, fontweight="bold")
    plt.xlabel("Width (pixels)", fontsize=11)
    plt.ylabel("Height (pixels)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    dim_plot_path = os.path.join(eda_dir, "image_dimensions.png")
    plt.savefig(dim_plot_path, dpi=300)
    plt.close()
    logger.info(f"Saved: {dim_plot_path}")

    print("\nEDA completed successfully! All plots generated in outputs/eda/")

if __name__ == "__main__":
    run_eda()
