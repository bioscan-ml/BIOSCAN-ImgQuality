from collections import defaultdict
import csv
import json
import os
import pandas as pd
from bioscan_imgquality.models.train_helper_functions import open_config

"""
This script generates image annotations and converts them into one-hot encoded class labels.  

Input:
- JSON file with image verifications (includes what category(s) an image belongs to)

Output:
- A CSV file containing:
  - The full path of each image.  
  - Its corresponding one-hot encoded vector, indicating membership in one or more classes.  
"""


# Builds a dictionary mapping model_id to class type from JSON verifications file.
def model_id_to_class_map(json_path, multilabel_mode=True):

    with open(json_path, "r") as f:
        data = json.load(f)

    id_to_class_map = {}
    for entry in data:
        model_id = entry["model_id"]
        cls_arr = entry["type"]

        for category in cls_arr:
            # Does not include mapping of multilabelled images if we only require single/multiclass image labels.
            if multilabel_mode == False and len(cls_arr) > 1:
                break

            if model_id not in id_to_class_map:
                id_to_class_map[model_id] = []
            id_to_class_map[model_id].append(category)

    # print(id_to_class_map)
    return id_to_class_map


# Annotates images based on model_ids and class mapping.
def multilabel_annotate_verified_imgs(
    input_imgs, classes, class_label_map, id_to_class_map, multilabel_mode=True
):

    if multilabel_mode:
        # initialize a dictionary with the classes encoded as zero by default
        annotations = defaultdict(lambda: {cls: 0 for cls in classes})

    else:
        annotations = defaultdict(lambda: {"label": None})

    count = 0
    num_imgs_in_mapping = len(id_to_class_map)

    # Go through all BIOSCAN-5M images
    for dirpath, _, imgs in os.walk(input_imgs):

        if count >= num_imgs_in_mapping:  # stop early once all images are found
            break

        for img in os.listdir(dirpath):
            img_name = os.path.splitext(img)[0]

            # Gets the full image path and classes
            if img_name in id_to_class_map:
                classes_to_mark = id_to_class_map[img_name]
                img_path = os.path.join(dirpath, img)

                for cls in classes_to_mark:
                    if cls not in classes:
                        continue  # Skip unknown classes

                    if multilabel_mode:
                        annotations[img_path][cls] = 1  # Mark the selected class
                    else:
                        annotations[img_path]["label"] = class_label_map[cls]

                count += 1

    print(f"Annotated {count} verified images.")
    return annotations


def binary_annotate_data(input_imgs, classes, id_to_class_map, target_cls):
    annotations = {}  # Don't need defaultdict for binary
    count = 0
    num_imgs_in_mapping = len(id_to_class_map)

    # Go through all BIOSCAN-5M images
    for dirpath, _, imgs in os.walk(input_imgs):
        if count >= num_imgs_in_mapping:
            break

        for img in os.listdir(dirpath):
            img_name = os.path.splitext(img)[0]

            if img_name in id_to_class_map:
                classes_to_mark = id_to_class_map[img_name]
                img_path = os.path.join(dirpath, img)

                # TRUE BINARY LOGIC: Check if target class is present
                has_target_class = any(
                    cls == target_cls for cls in classes_to_mark if cls in classes
                )

                # Assign binary label: 1 if has target class, 0 otherwise
                annotations[img_path] = {
                    "label": 1 if has_target_class else 0  # Only 0 or 1!
                }
                count += 1

    return annotations


# Updates the pipelined model's annotations with the new target class at each iteration
def update_pipelined_anns_labels_and_filter_val(
    ann_splits, id_to_class_map, val_anns_pth, classified, cls
):

    for ann_path in ann_splits:
        df = pd.read_csv(ann_path)

        # Remove already classified images from validation
        if ann_path == val_anns_pth:
            df = df[~df["filename"].isin(classified)]

        # Update labels
        for idx, ref_row in df.iterrows():
            img_path = ref_row["filename"]
            img_basename = os.path.splitext(os.path.basename(img_path))[0]

            if id_to_class_map[img_basename][0] != cls:
                df.at[idx, "label"] = 0
            else:
                df.at[idx, "label"] = 1

        # Save updated CSV
        df.to_csv(ann_path, index=False)


# writes the annotations to a csv file
def write_multilabel_anns_to_csv(classes, annotations, sample_anns_csv):

    # Remove existing annotations
    if os.path.exists(sample_anns_csv):
        os.remove(sample_anns_csv)

    with open(sample_anns_csv, "a", newline="") as f:
        writer = csv.writer(f)

        # add the filename and class headers at the top
        writer.writerow(["filename"] + classes)

        # write the path and corresponding encoded labels
        for img_path, label_dict in annotations.items():
            row = [img_path] + [label_dict[cls] for cls in classes]
            writer.writerow(row)

    print(f"Appended annotations to: {sample_anns_csv}")


def write_multiclass_binary_anns_csv(annotations, sample_anns_csv):

    # Remove existing annotations
    if os.path.exists(sample_anns_csv):
        os.remove(sample_anns_csv)

    with open(sample_anns_csv, "a", newline="") as f:
        writer = csv.writer(f)

        # add the filename and label headers
        writer.writerow(["filename"] + ["label"])

        # write the path and corresponding label
        for img_path, label_dict in annotations.items():
            row = [img_path] + [label_dict["label"]]
            writer.writerow(row)

    print(f"Appended annotations to: {sample_anns_csv}")


if __name__ == "__main__":

    config_path = "config.yaml"
    cfg = open_config(config_path)
    classes = cfg["global_classes"]["classes"]
    class_label_map = cfg["global_classes"]["class_label_map"]
    sample_anns = cfg["sample_classes"]["sample_anns"]
    bioscan_5m_imgs = cfg["global_paths"]["bioscan_5m_imgs"]
    verified_imgs_json_path = cfg["verified_imgs"]["json_path"]

    failed_crop_imgs_json_pth = cfg["failed_crop_subset"]["failed_crop_json"]
    failed_crop_multiclass_anns = cfg["failed_crop_subset"][
        "failed_crop_multiclass_anns"
    ]

    id_to_class_map = model_id_to_class_map(
        verified_imgs_json_path, multilabel_mode=True
    )

    annotations = multilabel_annotate_verified_imgs(
        bioscan_5m_imgs, classes, class_label_map, id_to_class_map, multilabel_mode=True
    )
    # write_multiclass_binary_anns_csv(annotations, failed_crop_anns)
    write_multilabel_anns_to_csv(classes, annotations, sample_anns)
