import os
import random
import pandas as pd
from sklearn.model_selection import train_test_split

from bioscan_imgquality.models.train_helper_functions import open_config
from bioscan_imgquality.data_processing.split_to_hdf5 import update_hdf5_with_new_split


def get_global_split(val_test_ratio, test_ratio, img_anns, output_dir, seed=42,
                      metadata_source="release", update_hdf5=True):
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(img_anns)

    # Path to split csv
    split_csv = os.path.join(output_dir, "annotations_with_splits.csv")

    # If the split CSV already exists, load it
    if os.path.exists(split_csv):
        existing_df = pd.read_csv(split_csv)

        # Find new images that are not in existing CSV
        new_imgs = df[~df["id"].isin(existing_df["id"])]

        if len(new_imgs) > 0:
            print(f"Found {len(new_imgs)} new images. Adding to splits...")

            # Split only new images
            train_df, val_test_df = train_test_split(
                new_imgs, test_size=val_test_ratio, random_state=seed, stratify=None
            )
            val_df, test_df = train_test_split(
                val_test_df, test_size=test_ratio, random_state=seed, stratify=None
            )

            # Assign splits
            train_df = train_df.copy(); train_df["split"] = "train"
            val_df = val_df.copy(); val_df["split"] = "val"
            test_df = test_df.copy(); test_df["split"] = "test"

            # Merge new splits with existing
            updated_df = pd.concat([existing_df, train_df, val_df, test_df], ignore_index=True)

            # Save updated CSV
            updated_df.to_csv(split_csv, index=False)
            print(f"Updated annotations_with_splits.csv with {len(new_imgs)} new images")

            # Add newly-split samples into the HDF5 (path/labels come from config.yaml)
            if update_hdf5:
                new_split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
                update_hdf5_with_new_split(new_split_df, metadata_source=metadata_source)

        else:
            print("No new images found. Using existing split CSV.")
            updated_df = existing_df

    else:
        print("No existing split file found. Creating new one...")

        # First-time split
        train_df, val_test_df = train_test_split(
            df, test_size=val_test_ratio, random_state=seed, stratify=None
        )
        val_df, test_df = train_test_split(
            val_test_df, test_size=test_ratio, random_state=seed, stratify=None
        )

        # Assign splits
        train_df = train_df.copy(); train_df["split"] = "train"
        val_df = val_df.copy(); val_df["split"] = "val"
        test_df = test_df.copy(); test_df["split"] = "test"

        updated_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        updated_df.to_csv(split_csv, index=False)
        print(f"Created new annotations_with_splits.csv with {len(updated_df)} images")

    # Breakdown counts
    train_df = updated_df[updated_df["split"] == "train"]
    val_df = updated_df[updated_df["split"] == "val"]
    test_df = updated_df[updated_df["split"] == "test"]

    train_df_breakdown = get_split_breakdown(train_df)
    val_df_breakdown = get_split_breakdown(val_df)
    test_df_breakdown = get_split_breakdown(test_df)

    # print("NUM TRAIN IMGS:", len(train_df), train_df_breakdown)
    # print("NUM VAL IMGS:", len(val_df), val_df_breakdown)
    # print("NUM TEST IMGS:", len(test_df), test_df_breakdown)

    return train_df, val_df, test_df, train_df_breakdown, val_df_breakdown, test_df_breakdown


def split_to_csv(train_df, val_df, test_df, train_anns_pth, val_anns_pth, test_anns_pth):
    train_df.to_csv(train_anns_pth, index=False)
    val_df.to_csv(val_anns_pth, index=False)
    test_df.to_csv(test_anns_pth, index=False)
    return train_df, val_df, test_df


def get_split_breakdown(split_df):
    config_path = "config.yaml"
    cfg = open_config(config_path)
    classes = cfg["global_classes"]["classes"]

    num_img_breakdown = {cls: 0 for cls in classes}
    num_img_breakdown["multilabeled"] = 0
    num_img_breakdown["total"] = len(split_df)

    for _, row in split_df.iterrows():
        row_classes = [cls for cls in classes if row[cls] == 1]
        for cls in row_classes:
            num_img_breakdown[cls] += 1
        if len(row_classes) > 1:
            num_img_breakdown["multilabeled"] += 1

    return num_img_breakdown
