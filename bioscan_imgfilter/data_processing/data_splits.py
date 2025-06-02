from collections import defaultdict
import os
import shutil
import random
import pandas as pd


def get_global_split(filtered_dir, train_ratio=0.70, val_ratio=0.30):
    """
    Returns a split dict assigning images to train/val/test.
    Prioritizes augmented (aug*) images in train, allowing more original images in val/test.
    """
    split_dict = {"train": [], "val": [], "test": []}
    aug_imgs = []
    original_imgs = []
    seed = 42

    random.seed(seed)

    for cls in ["empty", "blurry", "fragmented", "valid"]:
        class_dir = os.path.join(filtered_dir, cls)
        for f in os.listdir(class_dir):
            if not f.endswith(".jpg"):
                continue
            rel_path = os.path.join(cls, f)
            if f.startswith("aug"):
                aug_imgs.append(rel_path)
            else:
                original_imgs.append(rel_path)

    total = len(aug_imgs) + len(original_imgs)
    n_train = int(train_ratio * total)
    n_val = int(val_ratio * total)
    n_test = total - n_train - n_val  # Remainder to test

    # Shuffle both sets
    random.shuffle(aug_imgs)
    random.shuffle(original_imgs)

    # First, fill train with as many aug images as possible
    train_set = aug_imgs[:n_train]
    aug_used = len(train_set)

    # Fill rest of train with original imgs
    remaining_train = n_train - aug_used
    if remaining_train > 0:
        train_set += original_imgs[:remaining_train]

    # Remove used originals
    remaining_originals = original_imgs[remaining_train:]

    # Split remaining originals into val and test
    val_set = remaining_originals[:n_val]
    test_set = remaining_originals[n_val : n_val + n_test]

    # Assign to split_dict
    split_dict["train"] = train_set
    split_dict["val"] = val_set
    split_dict["test"] = test_set

    return split_dict


def binary_split_data(filtered_dir, output_dir, target_category, split_dict):
    os.makedirs(output_dir, exist_ok=True)

    target_counts = {}
    other_counts = {}

    for phase in ["train", "val", "test"]:
        target_folder = os.path.join(output_dir, phase, target_category)
        other_folder = os.path.join(output_dir, phase, "others")

        os.makedirs(target_folder, exist_ok=True)
        os.makedirs(other_folder, exist_ok=True)

        target_count = 0
        other_count = 0

        for img in split_dict[phase]:
            cls, filename = img.split("/")
            src_path = os.path.join(filtered_dir, cls, filename)

            if cls == target_category:
                dst_path = os.path.join(target_folder, filename)
                target_count += 1
            else:
                dst_path = os.path.join(other_folder, filename)
                other_count += 1

            shutil.copyfile(src_path, dst_path)

        target_counts[phase] = target_count
        other_counts[phase] = other_count

    return {"target_counts": target_counts, "other_counts": other_counts}


def multiclass_split_data(filtered_dir, output_dir, split_dict):
    counts = defaultdict(lambda: defaultdict(int))

    for phase in ["train", "val", "test"]:
        # Create folders for all classes found in split_dict for this phase
        classes_in_phase = set(img.split("/")[0] for img in split_dict.get(phase, []))
        for cls in classes_in_phase:
            folder_path = os.path.join(output_dir, phase, cls)
            os.makedirs(folder_path, exist_ok=True)

        for img in split_dict.get(phase, []):
            cls, filename = img.split("/", 1)
            src_path = os.path.join(filtered_dir, cls, filename)
            dst_path = os.path.join(output_dir, phase, cls, filename)
            shutil.copyfile(src_path, dst_path)
            counts[phase][cls] += 1

    return counts


def multilabel_split_data(
    output_dir,
    img_anns,
    train_ann_pth,
    val_ann_pth,
    test_ann_pth,
    train_ratio,
    val_ratio,
):

    seed = 42

    random.seed(seed)
    aug_imgs = []
    original_imgs = []

    for split in ["train", "val", "test"]:
        target_folder = os.path.join(output_dir, split)
        os.makedirs(target_folder, exist_ok=True)

    df = pd.read_csv(img_anns)
    for filename_path in df["filename"]:

        just_filename = os.path.basename(filename_path)
        if just_filename.startswith("aug"):
            aug_imgs.append(filename_path)
        else:
            original_imgs.append(filename_path)

    total = len(aug_imgs) + len(original_imgs)
    n_train = int(train_ratio * total)
    n_val = int(val_ratio * total)
    n_test = total - n_train - n_val  # Remainder to test

    # Shuffle both sets
    random.shuffle(aug_imgs)
    random.shuffle(original_imgs)

    # First, fill train with as many aug images as possible
    train_set = aug_imgs[:n_train]
    aug_used = len(train_set)

    # Fill rest of train with original imgs
    remaining_train = n_train - aug_used
    if remaining_train > 0:
        train_set += original_imgs[:remaining_train]

    # Remove used originals
    remaining_originals = original_imgs[remaining_train:]

    # Split remaining originals into val and test
    val_set = remaining_originals[:n_val]
    test_set = remaining_originals[n_val : n_val + n_test]

    train_df = df[df["filename"].isin(train_set)]
    val_df = df[df["filename"].isin(val_set)]
    test_df = df[df["filename"].isin(test_set)]

    train_df.to_csv(train_ann_pth, index=False)
    val_df.to_csv(val_ann_pth, index=False)
    test_df.to_csv(test_ann_pth, index=False)

    return train_df, val_df


def copy_to_train_test_val(df, src_dir, dst_dir):

    count = 0
    for filename_path in df["filename"]:
        src = os.path.join(src_dir, filename_path)
        just_filename = os.path.basename(filename_path)
        dst = os.path.join(dst_dir, just_filename)

        os.makedirs(dst_dir, exist_ok=True)

        if os.path.exists(src):
            shutil.copy2(src, dst)
            count += 1
        else:
            print(f"Missing file: {src}")

    return count
