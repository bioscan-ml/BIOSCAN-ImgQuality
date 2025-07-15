from collections import defaultdict
import csv
import json
import os
import shutil
from bioscan_imgfilter.models.train_helper_functions import open_config
from datetime import datetime


def model_id_to_class_map(json_path):
    """
    Builds a dictionary mapping model_id to latest class type from JSON.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    latest_entries = {}
    for entry in data:
        model_id = entry["model_id"]
        cls = entry["type"]
        if cls == "frag":
            cls = "fragmented"
        entry_time = datetime.fromisoformat(entry["time"])

        if (model_id not in latest_entries) or (entry_time > latest_entries[model_id]["time"]):
            latest_entries[model_id] = {"type": cls, "time": entry_time}

            

    return {mid: info["type"] for mid, info in latest_entries.items()}


def annotate_verified_imgs(input_imgs, verified_imgs_csv, classes, id_to_class):
    """
    Annotates verified images based on model_ids and class mapping.
    """
    annotations = defaultdict(lambda: {cls: 0 for cls in classes})
    count = 0

    for dirpath, _, imgs in os.walk(input_imgs):
        for img in imgs:
            img_name = os.path.splitext(img)[0]
            if img_name in id_to_class:
                cls_to_mark = id_to_class[img_name]
                
                if cls_to_mark not in classes:
                    continue  # Skip unknown classes

                count += 1
                img_path = os.path.join(dirpath, img)
                annotations[img_path][cls_to_mark] = 1  # Mark the selected class

    print(f"Annotated {count} verified images.")

    file_exists = os.path.isfile(verified_imgs_csv)

    with open(verified_imgs_csv, "a", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow(["filename"] + classes)

        for img_path, label_dict in annotations.items():
            row = [img_path] + [label_dict[cls] for cls in classes]
            writer.writerow(row)

    print(f"Appended annotations to: {verified_imgs_csv}")


if __name__ == "__main__":

    config_path = "config.yaml"
    cfg = open_config(config_path)
    classes = cfg["global_classes"]["classes"]
    verified_test_anns = cfg["test_classes"]["verified_test_anns"]
    bioscan_5m_imgs = cfg["global_paths"]["bioscan_5m_imgs"]

    json_path = "dataset/metadata/verifications.json"
    id_to_class_map = model_id_to_class_map(json_path)

    annotate_verified_imgs(
        bioscan_5m_imgs,
        verified_test_anns,
        classes,
        id_to_class_map,
    )
