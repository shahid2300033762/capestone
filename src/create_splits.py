import os
import glob
import hashlib
import pandas as pd
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.utils import set_seed, ensure_dirs, save_json, get_logger

logger = get_logger("DataSplitting")

def compute_image_hash(image_path: str) -> str:
    """Compute deterministic MD5 hash of raw RGB image pixel data."""
    try:
        with Image.open(image_path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_bytes = img.tobytes()
            return hashlib.md5(img_bytes).hexdigest()
    except Exception as e:
        logger.warning(f"Failed to hash image {image_path}: {e}")
        return ""

def verify_image_leakage(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str) -> dict:
    """
    Verify both ID overlap and image-content duplicate overlap across splits.
    Generates outputs/leakage_report.json.
    """
    logger.info("Verifying image hashes for zero content leakage...")

    train_ids = set(train_df["image_id"])
    val_ids = set(val_df["image_id"])
    test_ids = set(test_df["image_id"])

    # ID overlaps
    train_val_id_overlap = list(train_ids.intersection(val_ids))
    train_test_id_overlap = list(train_ids.intersection(test_ids))
    val_test_id_overlap = list(val_ids.intersection(test_ids))
    total_id_overlap = len(train_val_id_overlap) + len(train_test_id_overlap) + len(val_test_id_overlap)

    # Content hash overlaps
    train_hashes = set(train_df["image_hash"]) - {""}
    val_hashes = set(val_df["image_hash"]) - {""}
    test_hashes = set(test_df["image_hash"]) - {""}

    train_val_hash_overlap = list(train_hashes.intersection(val_hashes))
    train_test_hash_overlap = list(train_hashes.intersection(test_hashes))
    val_test_hash_overlap = list(val_hashes.intersection(test_hashes))
    total_hash_overlap = len(train_val_hash_overlap) + len(train_test_hash_overlap) + len(val_test_hash_overlap)

    leakage_status = "NO_LEAKAGE" if (total_id_overlap == 0 and total_hash_overlap == 0) else "LEAKAGE_DETECTED"

    report = {
        "status": leakage_status,
        "summary_message": "No cross-split image-content duplicates detected" if leakage_status == "NO_LEAKAGE" else f"LEAKAGE DETECTED! Found {total_hash_overlap} content overlaps.",
        "id_leakage": {
            "train_val_overlap_count": len(train_val_id_overlap),
            "train_test_overlap_count": len(train_test_id_overlap),
            "val_test_overlap_count": len(val_test_id_overlap),
            "total_id_overlaps": total_id_overlap
        },
        "content_hash_leakage": {
            "train_val_hash_overlap_count": len(train_val_hash_overlap),
            "train_test_hash_overlap_count": len(train_test_hash_overlap),
            "val_test_hash_overlap_count": len(val_test_hash_overlap),
            "total_hash_overlaps": total_hash_overlap
        },
        "split_counts": {
            "train_samples": len(train_df),
            "validation_samples": len(val_df),
            "test_samples": len(test_df)
        }
    }

    report_path = os.path.join(output_dir, "leakage_report.json")
    save_json(report, report_path)
    logger.info(f"Saved image leakage report to: {report_path}")
    print(f"\n[LEAKAGE CHECK] {report['summary_message']}")

    return report

def create_splits(config_path: str = "config.yaml") -> None:
    """Create stratified 70/15/15 splits with ID & Image-Content leakage prevention."""
    cfg = load_config(config_path)
    set_seed(cfg.seed)

    print("\n============================================================")
    print("                STRATIFIED DATA SPLITTING                   ")
    print("============================================================\n")

    splits_dir = cfg.output_dirs["data_splits"]
    outputs_dir = cfg.output_dirs["outputs"]
    ensure_dirs([splits_dir, outputs_dir])

    csv_path = cfg.labels_file
    image_dir = cfg.image_dir

    df = pd.read_csv(csv_path)
    id_col = "id_code" if "id_code" in df.columns else df.columns[0]
    label_col = "diagnosis" if "diagnosis" in df.columns else df.columns[1]

    # Index image files
    all_image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        all_image_files.extend(glob.glob(os.path.join(image_dir, "**", ext), recursive=True))

    file_map = {os.path.basename(p): p for p in all_image_files}
    for p in all_image_files:
        file_map[os.path.splitext(os.path.basename(p))[0]] = p

    # Build full clean dataframe
    records = []
    for idx, row in df.iterrows():
        img_id = str(row[id_col]).strip()
        label = int(row[label_col])

        matched_path = file_map.get(img_id) or file_map.get(f"{img_id}.png") or file_map.get(f"{img_id}.jpg")
        if matched_path and os.path.exists(matched_path):
            records.append({
                "image_id": img_id,
                "image_path": matched_path,
                "diagnosis": label,
                "class_name": cfg.class_names[label]
            })

    full_df = pd.DataFrame(records)
    logger.info(f"Total valid samples before hash deduplication: {len(full_df)}")

    # Compute hashes and deduplicate
    logger.info("Computing image pixel hashes for strict deduplication...")
    full_df["image_hash"] = full_df["image_path"].apply(compute_image_hash)
    
    dup_count = full_df["image_hash"].duplicated().sum()
    if dup_count > 0:
        logger.info(f"Deduplicating {dup_count} duplicate image content records...")
        full_df = full_df.drop_duplicates(subset=["image_hash"], keep="first").reset_index(drop=True)

    logger.info(f"Total unique image samples for splitting: {len(full_df)}")

    # Splitting strategy: 70% Train, 30% Temp -> Split Temp into 15% Val and 15% Test
    val_test_ratio = cfg.split_ratios["validation"] + cfg.split_ratios["test"]
    test_ratio_of_temp = cfg.split_ratios["test"] / val_test_ratio

    train_df, temp_df = train_test_split(
        full_df,
        test_size=val_test_ratio,
        stratify=full_df["diagnosis"],
        random_state=cfg.seed
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio_of_temp,
        stratify=temp_df["diagnosis"],
        random_state=cfg.seed
    )

    # Perform Image Leakage Check & Save Report
    leakage_report = verify_image_leakage(train_df, val_df, test_df, outputs_dir)

    if leakage_report["status"] != "NO_LEAKAGE":
        raise ValueError("DATA LEAKAGE DETECTED! Stopping split generation.")

    # Save split files
    train_path = os.path.join(splits_dir, "train.csv")
    val_path = os.path.join(splits_dir, "validation.csv")
    test_path = os.path.join(splits_dir, "test.csv")

    train_df[["image_id", "image_path", "diagnosis", "class_name"]].to_csv(train_path, index=False)
    val_df[["image_id", "image_path", "diagnosis", "class_name"]].to_csv(val_path, index=False)
    test_df[["image_id", "image_path", "diagnosis", "class_name"]].to_csv(test_path, index=False)

    print(f"Splits saved successfully:")
    print(f"  • Train:      {len(train_df)} samples ({len(train_df)/len(full_df)*100:.1f}%) -> {train_path}")
    print(f"  • Validation: {len(val_df)} samples ({len(val_df)/len(full_df)*100:.1f}%) -> {val_path}")
    print(f"  • Test:       {len(test_df)} samples ({len(test_df)/len(full_df)*100:.1f}%) -> {test_path}")

if __name__ == "__main__":
    create_splits()
