import os
import csv
from collections import defaultdict
import yaml

# Open config file
config_path = "bioscan_imgfilter/data_processing/config.yaml"
with open(config_path, "r") as file:
    cfg = yaml.safe_load(file)


def annotate_data(input_dir, output_dir):
    dir_names = cfg["global_classes"]["classes"]

    annotations = defaultdict(lambda: {dir: 0 for dir in dir_names})

    for dir in dir_names:
        img_path = os.path.join(input_dir, dir)

        for fname in os.listdir(img_path):
            if fname.endswith(".jpg"):

                rel_path = f"{dir}/{fname}"
                annotations[rel_path][dir] = 1

    # Write to CSV
    os.makedirs(os.path.dirname(output_dir), exist_ok=True)
    with open(output_dir, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename"] + dir_names)
        for rel_path, label_dict in annotations.items():
            row = [rel_path] + [label_dict[dir] for dir in dir_names]
            writer.writerow(row)


# Run it
input_dir = cfg["global_paths"]["src_dir"]
output_dir = cfg["multilabel"]["img_anns"]
annotate_data(input_dir, output_dir)
