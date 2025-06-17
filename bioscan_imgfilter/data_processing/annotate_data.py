import os
import csv
from collections import defaultdict
from bioscan_imgfilter.models.train_helper_functions import open_config


def multilabel_annotate_data(input_dir, output_dir, classes):
    annotations = defaultdict(lambda: {cls: 0 for cls in classes})

    for cls in classes:
        img_path = os.path.join(input_dir, cls)
        if not os.path.isdir(img_path):
            continue

        for fname in os.listdir(img_path):
            if fname.endswith(".jpg"):
                rel_path = f"{cls}/{fname}"
                annotations[rel_path][cls] = 1

    os.makedirs(os.path.dirname(output_dir), exist_ok=True)
    with open(output_dir, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename"] + classes)
        for rel_path, label_dict in annotations.items():
            row = [rel_path] + [label_dict[cls] for cls in classes]
            writer.writerow(row)


def multiclass_annotate_data(input_dir, output_dir, classes):
    annotations = []

    for cls in classes:
        cls_path = os.path.join(input_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        for fname in os.listdir(cls_path):
            if fname.endswith(".jpg"):
                rel_path = f"{cls}/{fname}"
                annotations.append((rel_path, cls))

    os.makedirs(os.path.dirname(output_dir), exist_ok=True)
    with open(output_dir, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(annotations)


import pandas as pd


def update_annotation_labels_and_filter_val(ann_splits, val_anns_pth, classified, cls):

    for ann_path in ann_splits:
        df = pd.read_csv(ann_path)

        # Drop val rows where image is in classified
        if ann_path == val_anns_pth:
            df = df[~df["filename"].isin(classified)]

        # Relabel: set to cls if match, else "other"
        df["label"] = df["filename"].apply(
            lambda x: cls if x.split("/")[0] == cls else "other"
        )

        df.to_csv(ann_path, index=False)


def binary_annotate_data(input_dir, output_csv, classes, target_cls):

    annotations = []

    for cls in classes:
        cls_path = os.path.join(input_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        if cls == target_cls:
            label = cls
        else:
            label = "other"

        for fname in os.listdir(cls_path):
            if fname.lower().endswith(".jpg"):
                rel_path = os.path.join(cls, fname)

                annotations.append((rel_path, label))

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(annotations)


def main():
    config_path = "bioscan_imgfilter/data_processing/config.yaml"
    cfg = open_config(config_path)

    input_dir = cfg["global_paths"]["src_dir"]
    classes = cfg["global_classes"]["classes"]

    multilabel_output = cfg["multilabel"]["img_anns"]
    multiclass_output = cfg["multiclass"]["img_anns"]

    multilabel_annotate_data(input_dir, multilabel_output, classes)
    multiclass_annotate_data(input_dir, multiclass_output, classes)


if __name__ == "__main__":
    main()
