import os
import glob
import pandas as pd
from PIL import Image
import json
from src.config import load_config
from src.utils import save_json, ensure_dirs, get_logger

logger = get_logger("DatasetValidation")

def validate_dataset(config_path: str = "config.yaml") -> dict:
    """Validate dataset structure, files, labels, and write report."""
    cfg = load_config(config_path)
    
    print("\n============================================================")
    print("                 DATASET VALIDATION STAGE                   ")
    print("============================================================\n")

    dataset_path = cfg.dataset_path
    csv_path = cfg.labels_file
    image_dir = cfg.image_dir

    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"CSV path: {csv_path}")
    logger.info(f"Image directory: {image_dir}")

    # Checks
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Labels CSV file does not exist: {csv_path}")
    if not os.path.exists(image_dir):
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")

    df = pd.read_csv(csv_path)
    logger.info(f"CSV successfully loaded. Columns: {list(df.columns)}")

    # Detect ID column and Label column
    id_col = None
    label_col = None
    for col in df.columns:
        if col.lower() in ['id_code', 'image_id', 'image', 'filename', 'id']:
            id_col = col
        if col.lower() in ['diagnosis', 'label', 'target', 'dr_level']:
            label_col = col

    if id_col is None:
        id_col = df.columns[0]
    if label_col is None:
        label_col = df.columns[1]

    logger.info(f"Detected ID column: '{id_col}', Label column: '{label_col}'")

    total_csv_records = len(df)
    duplicate_ids = df[id_col].duplicated().sum()

    # Index image files
    all_image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']:
        all_image_files.extend(glob.glob(os.path.join(image_dir, "**", ext), recursive=True))

    total_images_found = len(all_image_files)
    logger.info(f"Found {total_images_found} image files in {image_dir}")

    # Build filename map for quick lookup
    file_map = {}
    for path in all_image_files:
        basename = os.path.basename(path)
        file_map[basename] = path
        no_ext = os.path.splitext(basename)[0]
        file_map[no_ext] = path

    # Check images, missing, corrupted, dimensions, labels
    missing_images = 0
    corrupted_images = 0
    invalid_labels = 0
    dimensions = set()
    format_counts = {}

    matched_records = []

    for idx, row in df.iterrows():
        img_id = str(row[id_col]).strip()
        label = row[label_col]

        # Check label validity
        if pd.isna(label) or not isinstance(label, (int, float)) or int(label) not in cfg.class_names:
            invalid_labels += 1
            continue

        label_int = int(label)
        matched_path = None

        if img_id in file_map:
            matched_path = file_map[img_id]
        elif f"{img_id}.png" in file_map:
            matched_path = file_map[f"{img_id}.png"]
        elif f"{img_id}.jpg" in file_map:
            matched_path = file_map[f"{img_id}.jpg"]

        if matched_path is None or not os.path.exists(matched_path):
            missing_images += 1
        else:
            try:
                with Image.open(matched_path) as img:
                    dimensions.add(img.size)
                    fmt = img.format.upper() if img.format else "UNKNOWN"
                    format_counts[fmt] = format_counts.get(fmt, 0) + 1
                matched_records.append({
                    "image_id": img_id,
                    "image_path": matched_path,
                    "diagnosis": label_int,
                    "class_name": cfg.class_names[label_int]
                })
            except Exception as e:
                corrupted_images += 1

    matched_df = pd.DataFrame(matched_records)
    class_dist = matched_df["diagnosis"].value_counts().sort_index().to_dict()
    class_dist_named = {cfg.class_names[k]: int(v) for k, v in class_dist.items()}

    dim_str = ", ".join([f"{w}x{h}" for w, h in dimensions]) if dimensions else "Unknown"

    report = {
        "status": "VALIDATED",
        "dataset_path": dataset_path,
        "csv_path": csv_path,
        "image_dir": image_dir,
        "detected_columns": {
            "id_col": id_col,
            "label_col": label_col
        },
        "total_csv_records": total_csv_records,
        "total_images_found": total_images_found,
        "matched_valid_images": len(matched_records),
        "missing_images": missing_images,
        "corrupted_images": corrupted_images,
        "duplicate_ids": int(duplicate_ids),
        "invalid_labels": invalid_labels,
        "image_dimensions": dim_str,
        "image_formats": format_counts,
        "class_distribution_numeric": {int(k): int(v) for k, v in class_dist.items()},
        "class_distribution_named": class_dist_named
    }

    # Output directories setup
    for dir_key, dir_path in cfg.output_dirs.items():
        os.makedirs(dir_path, exist_ok=True)

    report_save_path = os.path.join(cfg.output_dirs["outputs"], "dataset_report.json")
    save_json(report, report_save_path)

    # Print summary as requested in Requirement 5
    print("\n------------------------------------------------------------")
    print("Dataset successfully detected and validated!")
    print(f"Dataset path: {dataset_path}")
    print(f"CSV path: {csv_path}")
    print(f"Image directory: {image_dir}")
    print(f"CSV records: {total_csv_records}")
    print(f"Images found: {total_images_found}")
    print(f"Matched valid images: {len(matched_records)}")
    print(f"Missing images: {missing_images}")
    print(f"Corrupted images: {corrupted_images}")
    print(f"Duplicate IDs: {duplicate_ids}")
    print(f"Image dimensions: {dim_str}")
    print("Class distribution:")
    for k, name in cfg.class_names.items():
        count = class_dist.get(k, 0)
        pct = (count / len(matched_records)) * 100 if len(matched_records) > 0 else 0
        print(f"  {k} - {name}: {count} ({pct:.2f}%)")
    print("------------------------------------------------------------\n")

    return report

if __name__ == "__main__":
    validate_dataset()
