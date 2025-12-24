import json
import csv
import os
from collections import defaultdict
from bioscan_imgquality.models.train_helper_functions import open_config


def model_id_to_class_map(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    id_to_class_map = defaultdict(list)
    for entry in data:
        model_id = entry["model_id"]
        cls_arr = entry["type"]
        id_to_class_map[model_id].extend(cls_arr)

    print(f"Loaded {len(id_to_class_map)} unique model IDs from JSON.")
    return id_to_class_map


def write_id_label_csv(classes, id_to_class_map, output_csv):
    """Writes a CSV with model_id and one-hot labels for each class."""

    # remove existing file if any
    if os.path.exists(output_csv):
        os.remove(output_csv)

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id"] + classes)

        for model_id, cls_list in id_to_class_map.items():
            label_vector = [1 if cls in cls_list else 0 for cls in classes]
            writer.writerow([model_id] + label_vector)

    print(f"✅ Wrote multilabel annotations to: {output_csv}")


if __name__ == "__main__":
    config_path = "config.yaml"
    cfg = open_config(config_path)

    classes = cfg["global_classes"]["classes"]
    verified_imgs_json_path = cfg["verified_imgs"]["json_path"]
    sample_anns = cfg["sample_classes"]["sample_anns"]

    id_to_class_map = model_id_to_class_map(verified_imgs_json_path)
    write_id_label_csv(classes, id_to_class_map, sample_anns)
