from collections import defaultdict
import os
import shutil
import random


def get_global_split(
    filtered_dir, train_ratio=0.50, val_ratio=0.35, test_ratio=0.15, seed=42
):
    """
    Returns a split dict assigning images to train/val/test.
    Prioritizes augmented (aug*) images in train, allowing more original images in val/test.
    """
    split_dict = {"train": [], "val": [], "test": []}
    aug_imgs = []
    original_imgs = []

    random.seed(seed)

    for cls in ["valid_imgs", "blurry_imgs", "fragmented_imgs", "empty_imgs"]:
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
    class_map = {
        "valid_imgs": "valid",
        "blurry_imgs": "blurry",
        "fragmented_imgs": "fragmented",
        "empty_imgs": "empty",
    }

    counts = defaultdict(lambda: defaultdict(int))

    for phase in ["train", "val", "test"]:
        for original_cls, new_cls in class_map.items():
            folder_path = os.path.join(output_dir, phase, new_cls)
            os.makedirs(folder_path, exist_ok=True)

        for img in split_dict[phase]:
            cls, filename = img.split("/")
            new_cls = class_map[cls]
            src_path = os.path.join(filtered_dir, cls, filename)
            dst_path = os.path.join(output_dir, phase, new_cls, filename)
            shutil.copyfile(src_path, dst_path)
            counts[phase][new_cls] += 1

    return counts
