from collections import defaultdict
import os
import shutil
import random
import pandas as pd
from collections import defaultdict


def get_global_split(train_ratio, val_ratio, img_anns, output_dir, seed=42):
    aug_imgs = []
    original_imgs = []

    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(img_anns)

    for filename_path in df["filename"]:
        just_filename = os.path.basename(filename_path)
        if just_filename.startswith("aug"):
            aug_imgs.append(filename_path)
        else:
            original_imgs.append(filename_path)

    random.shuffle(aug_imgs)
    random.shuffle(original_imgs)

    n_total = len(original_imgs)
    n_val = int(val_ratio * n_total)
    n_test = int((1 - train_ratio - val_ratio) * n_total)
    n_train = n_total - n_val - n_test

    train_set = aug_imgs + original_imgs[:n_train]
    remaining_originals = original_imgs[n_train:]

    val_set = remaining_originals[:n_val]
    test_set = remaining_originals[n_val : n_val + n_test]

    train_df = df[df["filename"].isin(train_set)]
    val_df = df[df["filename"].isin(val_set)]
    test_df = df[df["filename"].isin(test_set)]

    return train_df, val_df, test_df


def split_to_csv(
    train_df, val_df, test_df, train_anns_pth, val_anns_pth, test_anns_pth
):

    train_df.to_csv(train_anns_pth, index=False)
    val_df.to_csv(val_anns_pth, index=False)
    test_df.to_csv(test_anns_pth, index=False)

    return train_df, val_df, test_df


def count_classes_in_csv_by_folder(train_csv, val_csv, test_csv):
    def extract_class_counts(csv_path):
        df = pd.read_csv(csv_path)
        class_counts = defaultdict(int)
        for filepath in df["filename"]:
            class_name = filepath.split("/")[0]
            class_counts[class_name] += 1
        return class_counts

    for split_name, csv_path in zip(
        ["Train", "Val", "Test"], [train_csv, val_csv, test_csv]
    ):
        print(f"\n{split_name} Set Class Counts:")
        class_counts = extract_class_counts(csv_path)
        for cls_name, count in class_counts.items():
            print(f"  {cls_name}: {count}")
