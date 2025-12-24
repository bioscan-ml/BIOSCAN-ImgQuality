import argparse
import os
import torch
from PIL import Image
import os, csv
from bioscan_imgquality.data_processing.dataloaders import get_transforms
from bioscan_imgquality.models.train_helper_functions import (
    initialize_dual_stream_model,
    initialize_shared_dual_stream_model,
    initialize_multi_class_label_model,
    open_config,
)
"""
This file applies multilabel inference to get probabilities for all quality categories
Input: user defined path which stores BIOSCAN related images
Output: CSV with image names and probabilities for all quality categories (excluding 'valid')
"""
def get_multilabel_probabilities(
    categories, inference_csv, input_dir
):
    if os.path.exists(inference_csv):
        os.remove(inference_csv)
    
    with open(inference_csv, "w", newline="") as inference_output:
        writer = csv.writer(inference_output)
        
        # CSV header: filename + probability for each category (excluding valid)
        header = ["filename"] + [f"{cat}_probability" for cat in categories]
        writer.writerow(header)
        
        # Go through the input images 
        for root, _, files in os.walk(input_dir):
            for filename in files:
                name_only, _ = os.path.splitext(filename)
                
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
                    
                    # Use sigmoid for multilabel 
                    probs = torch.sigmoid(logits)
                    probabilities = probs[0].cpu().numpy()
                
                # Prepare CSV row
                csv_row = [name_only]
                
                # Add probabilities for categories (excluding valid)
                # Filter out 'valid' probability to match headers
                valid_idx = classes.index('valid') if 'valid' in classes else None
                
                for i, prob in enumerate(probabilities):
                    if valid_idx is None or i != valid_idx:  # Skip valid probability
                        csv_row.append(f"{prob:.4f}")
                
                writer.writerow(csv_row)
                
                # # Print results
                # print(f"{name_only}:")
                # for cat, prob in zip(categories, probabilities):
                #     print(f"  {cat}: {prob:.4f}")
                # print("-" * 40)

if __name__ == "__main__":
    # Setup configuration
    config_path = "config.yaml"
    cfg = open_config(config_path)
    dropout = cfg["multilabel"]["dropout"]
    classes = cfg["global_classes"]["classes"]
    
    # Categories are quality issues only (no 'valid')
    categories = [cls for cls in classes if cls != 'valid']
    
    # Setup model - use full classes for loading checkpoint, then filter outputs
    model, device = initialize_shared_dual_stream_model(dropout, len(classes))
    checkpoint = torch.load(cfg["multilabel"]["ckpt_path"], map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # From user, get path for input images
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input image folder")
    parser.add_argument("--output", required=True, help="Output folder for CSV")
    args = parser.parse_args()
    
    input_dir = os.path.expanduser(args.input)
    output_dir = os.path.expanduser(args.output)
    os.makedirs(output_dir, exist_ok=True)
    
    inference_csv = os.path.join(output_dir, "image_probabilities.csv")
    
    print("Getting multilabel probabilities for all images...")
    print(f"Categories: {categories}")
    print("-" * 40)
    
    # Apply multilabel inference
    get_multilabel_probabilities(categories, inference_csv, input_dir)
    
    print(f"\nProbabilities saved to: {inference_csv}")