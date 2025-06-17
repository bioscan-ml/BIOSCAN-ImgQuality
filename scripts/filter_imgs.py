import argparse
import os
import torch
from torchvision import transforms
from PIL import Image
from shutil import copy2

# Import model initializer
from bioscan_imgfilter.models.train_helper_functions import (
    initialize_multi_class_label_model,
    open_config,
)

config_path = "bioscan_imgfilter/data_processing/config.yaml"
cfg = open_config(config_path)

dropout = cfg["global_finetuning_settings"]["droput"]
n_classes = cfg["global_classes"]["n_classes"]
lr = cfg["global_finetuning_settings"]["learning_rate"]
weight_decay = cfg["global_finetuning_settings"]["weight_decay"]

# Initialize model and optimizer
model, device = initialize_multi_class_label_model(dropout, n_classes)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

# Load checkpoint
checkpoint = torch.load(cfg["multiclass"]["ckpt_path"], map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
model.eval()

# Image transform
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),  # Adjust as needed
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def classify_images_in_folder(input_dir, output_dir=None, confidence_threshold=0.0):
    categories = cfg["global_classes"]["classes"]

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for name in categories:
            os.makedirs(os.path.join(output_dir, name), exist_ok=True)

    for root, _, files in os.walk(input_dir):
        for filename in files:
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            image_path = os.path.join(root, filename)
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as e:
                print(f"Skipping {image_path}: {e}")
                continue

            input_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probs).item()
                confidence = probs[0][predicted_class].item()

            category_name = categories[predicted_class]

            if output_dir and confidence >= confidence_threshold:
                dest_dir = os.path.join(output_dir, category_name)
                copy2(image_path, os.path.join(dest_dir, filename))
                print(f"{filename} -> {category_name} (Confidence: {confidence:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input image folder")
    parser.add_argument("--output", required=True, help="Output folder")
    args = parser.parse_args()
    input_dir = os.path.expanduser(args.input)
    output_dir = os.path.expanduser(args.output)
    classify_images_in_folder(input_dir, output_dir, confidence_threshold=0.7)
