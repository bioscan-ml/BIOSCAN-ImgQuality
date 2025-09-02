import argparse
import os
import torch
from PIL import Image
import shutil
from bioscan_imgquality.data_processing.dataloaders import get_transforms
from bioscan_imgquality.models.train_helper_functions import (
    initialize_multi_class_label_model,
    open_config,
)

"""
This file applies inference based on the multilabel model (can also switch to multiclass)

Input: user defined path which stores BIOSCAN related images

Output: user defined destination path which sorts images into folders based on their image qualities 
"""


def classify_imgs_by_img_quality(
    classes, input_dir, output_dir=None, confidence_threshold=0.0
):

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for cls in classes:
            os.makedirs(os.path.join(output_dir, cls), exist_ok=True)

    for root, _, files in os.walk(input_dir):
        for filename in files:
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            img_path = os.path.join(root, filename)
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"Skipping {img_path}: {e}")
                continue

            _, inference_transform = get_transforms()
            input_tensor = inference_transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(input_tensor)
                probs = torch.softmax(logits, dim=1)
                predicted_label = torch.argmax(probs).item()
                confidence = probs[0][predicted_label].item()

            if output_dir and confidence >= confidence_threshold:
                class_name = classes[predicted_label]
                dest_path = os.path.join(output_dir, class_name, filename)
                shutil.copy(img_path, dest_path)
                print(f"{filename} -> {class_name} (Conf: {confidence:.2f})")


if __name__ == "__main__":

    # Setup configuration
    config_path = "config.yaml"
    cfg = open_config(config_path)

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

    # From user, get path for input images and their classified destinations
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input image folder")
    parser.add_argument("--output", required=True, help="Output folder")
    args = parser.parse_args()
    input_dir = os.path.expanduser(args.input)
    output_dir = os.path.expanduser(args.output)

    # Applies inference
    classify_imgs_by_img_quality(
        classes, input_dir, output_dir, confidence_threshold=0.0
    )
