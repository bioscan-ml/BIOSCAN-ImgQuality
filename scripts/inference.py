import os
import csv
import shutil
import torch
from PIL import Image
from bioscan_imgquality.data_processing.dataloaders import get_transforms
from bioscan_imgquality.models.train_helper_functions import (
    initialize_multi_class_label_model,
    open_config,
)


"""
This file applies inference based on the multilabel model (can also switch to multiclass)

Input: a csv file with the full image paths

Output: an "output" directory which sorts images into folders based on their image qualities 

Note: This file is meant to be run localy/for testing purposes, use "get_img_quality.py" for external user defined image paths. 
"""


# CSV + Folder Setup
def create_csvs(output_dir):
    csv_writers = {}
    for cls in categories:
        class_dir = os.path.join(output_dir, cls)
        os.makedirs(class_dir, exist_ok=True)
        csv_path = os.path.join(class_dir, f"{cls}.csv")
        f = open(csv_path, mode="w", newline="")
        writer = csv.writer(f)
        csv_writers[cls] = writer
    return csv_writers


def classify_imgs_by_img_quality(csv_file, output_dir, confidence_threshold=0.0):

    os.makedirs(output_dir, exist_ok=True)

    csv_writers = create_csvs(output_dir)

    # Read image paths from CSV file
    with open(csv_file, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            img_path = row[0]
            if not os.path.isfile(img_path):
                print(f"Skipping missing file: {img_path}")
                continue

            filename = os.path.basename(img_path)
            name_only = os.path.splitext(filename)[0]

            image = Image.open(img_path).convert("RGB")

            # Transforms
            _, inference_transform = get_transforms()
            input_tensor = inference_transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(input_tensor)
                probs = torch.softmax(logits, dim=1)
                predicted_label = torch.argmax(probs).item()
                confidence = probs[0][predicted_label].item()

            if confidence < confidence_threshold:
                continue

            class_name = categories[predicted_label]
            dest_path = os.path.join(output_dir, class_name, filename)
            shutil.copy(img_path, dest_path)
            csv_writers[class_name].writerow([name_only])
            print(f"{filename} -> {class_name} (Conf: {confidence:.2f})")


# Run
if __name__ == "__main__":

    # Setup configuration
    config_path = "config.yaml"
    cfg = open_config(config_path)

    output_dir = "dataset/output"

    csv_file = cfg["sample_classes"]["sample_anns"]
    dropout = cfg["multilabel"]["dropout"]
    classes = cfg["global_classes"]["classes"]
    categories = cfg["global_classes"]["classes"]
    lr = cfg["multilabel"]["learning_rate"]
    weight_decay = cfg["multilabel"]["weight_decay"]

    # Setup model
    model, device = initialize_multi_class_label_model(dropout, len(classes))
    checkpoint = torch.load(cfg["multilabel"]["ckpt_path"], map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Applies inference and records results in a csv file
    classify_imgs_by_img_quality(csv_file, output_dir, confidence_threshold=0.0)

    # Delete the initial test image csv file (optional)
    # os.remove(csv_file)
