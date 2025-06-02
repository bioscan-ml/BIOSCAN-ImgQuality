import os
import csv
from collections import defaultdict

def annotate_data(filtered_dir, output_file="dataset/annotations.csv"):
    dir_names = ["empty", "blurry", "fragmented", "valid"]

    annotations = defaultdict(lambda: {dir: 0 for dir in dir_names})

    # for dir in dir_names
    for dir in dir_names:
        img_path = os.path.join(filtered_dir, dir)

        for fname in os.listdir(img_path):
            if(fname.endswith(".jpg")):

                rel_path = f"{dir}/{fname}"
                annotations[rel_path][dir] = 1

    # Write to CSV
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename"] + dir_names)
        for rel_path, label_dict in annotations.items():
            row = [rel_path] + [label_dict[dir] for dir in dir_names]
            writer.writerow(row)

# Run it
filtered_dir = "dataset/filtered_imgs"
annotate_data(filtered_dir, output_file="dataset/annotations.csv")