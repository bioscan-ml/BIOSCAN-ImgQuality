import json
import os
import csv
import pickle
import shutil
import torch
from PIL import Image
from bioscan_imgquality.data_processing.dataloaders import get_transforms
from bioscan_imgquality.models.train_helper_functions import (
    initialize_dual_stream_model,
    initialize_shared_dual_stream_model,
    initialize_multi_class_label_model,
    open_config,
)


"""
This file applies inference based on the multilabel model (can also switch to multiclass)

Input: a csv file with the full image paths

Output: an "output" directory which sorts images into folders based on their image qualities 

Note: This file is meant to be run localy/for testing purposes, use "get_img_quality.py" for external user defined image paths. 
"""

def classify_imgs_by_img_quality(
    input_file, inference_csv, uncropped_cache_file, cropped_cache_file, categories
):
    # Load cached paths
    with open(uncropped_cache_file, "rb") as f:
        uncropped_cache = pickle.load(f)
    with open(cropped_cache_file, "rb") as f:
        cropped_cache = pickle.load(f)

    # Remove old CSV if exists
    if os.path.exists(inference_csv):
        os.remove(inference_csv)

    # Load JSON input
    with open(input_file, "r") as f:
        data = json.load(f)

    # Open CSV once for writing
    with open(inference_csv, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        header = ["filename"] + [f"{cat}_probability" for cat in categories]
        writer.writerow(header)

        # Iterate over JSON items
        for item in data:
            img_id = item["id"]

            uncropped_path = uncropped_cache.get(img_id)
            cropped_path = cropped_cache.get(img_id)

            # Load images
            uncropped_img = Image.open(uncropped_path).convert("RGB")
            cropped_img = Image.open(cropped_path).convert("RGB")

            # Transforms
            _, inference_transform = get_transforms()
            uncropped_tensor = inference_transform(uncropped_img).unsqueeze(0).to(device)
            cropped_tensor = inference_transform(cropped_img).unsqueeze(0).to(device)

            # Multilabel inference
            with torch.no_grad():
                # logits = model(uncropped_tensor, cropped_tensor)
                logits = model(uncropped_tensor)

                probs = torch.sigmoid(logits)[0].cpu().numpy()

            # Skip 'valid' class in output
            valid_idx = classes.index('valid') if 'valid' in classes else None
            # csv_row = [img_id] + [
            #     f"{p:.4f}" for i, p in enumerate(probs) if valid_idx is None or i != valid_idx
            # ]
            csv_row = [img_id] + [
                f"{p:.4f}" for i, p in enumerate(probs)
            ]

            writer.writerow(csv_row)
            print(f"Processed {img_id}")

# Run
if __name__ == "__main__":

    # Setup configuration
    config_path = "config.yaml"
    cfg = open_config(config_path)

    output_dir = "dataset/inference_output"
    inference_csv = "dataset/inference.csv"
    uncropped_pckl_file_pth = 'dataset/BIOSCAN_5M_original_256/bioscan5m/images/original_256/path_cache.pkl'
    cropped_pckl_file_pth = 'dataset/BIOSCAN_5M_cropped_256/bioscan5m/images/cropped_256/path_cache.pkl'

    input_file = cfg["sample_classes"]["sample_imgs_json_pth"]
    dropout = cfg["multilabel"]["dropout"]
    classes = cfg["global_classes"]["classes"]
    categories = [cls for cls in classes if cls != 'valid']
    lr = cfg["multilabel"]["learning_rate"]
    weight_decay = cfg["multilabel"]["weight_decay"]

    # Setup model
    model, device = initialize_multi_class_label_model(dropout, len(classes))
    checkpoint = torch.load(cfg["multilabel"]["ckpt_path"], map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Applies inference and records results 
    classify_imgs_by_img_quality(input_file, inference_csv, uncropped_pckl_file_pth, cropped_pckl_file_pth, classes)

    # Delete the initial test image csv file (optional)
    # os.remove(input_file)
