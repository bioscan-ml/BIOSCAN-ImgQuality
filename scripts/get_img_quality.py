import argparse
import torch
import os, csv
from bioscan_imgquality.data_processing.dataloaders import HDF5InferenceDataset, get_transforms
from bioscan_imgquality.models.train_helper_functions import (
    initialize_shared_dual_stream_model,
    open_config,
)
"""
This file applies multilabel inference to get probabilities for all quality categories
Input: HDF5 split to score
Output: CSV with image names and probabilities for all quality categories (excluding 'valid')
"""
def get_hdf5_probabilities(model, device, classes, writer, hdf5_path, split):
    _, inference_transform = get_transforms()
    dataset = HDF5InferenceDataset(
        hdf5_path=hdf5_path,
        split=split,
        transform=inference_transform,
    )

    valid_idx = classes.index("valid") if "valid" in classes else None
    count = 0

    for uncropped_img, cropped_img, pid in dataset:
        uncropped_tensor = uncropped_img.unsqueeze(0).to(device)
        cropped_tensor = cropped_img.unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(uncropped_tensor, cropped_tensor)
            probs = torch.sigmoid(logits)
            probabilities = probs[0].cpu().numpy()

        csv_row = [pid]
        for i, prob in enumerate(probabilities):
            if valid_idx is None or i != valid_idx:
                csv_row.append(f"{prob:.4f}")

        writer.writerow(csv_row)
        count += 1

    return count

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", default=None, help="Flat HDF5 file containing original/cropped images and a split dataset")
    parser.add_argument("--split", default=None, help="HDF5 split to score, e.g. test")
    parser.add_argument("--output", required=True, help="Output folder for CSV")
    parser.add_argument("--checkpoint", default=None, help="Path to a compatible multilabel checkpoint")
    args = parser.parse_args()

    config_path = "config.yaml"
    cfg = open_config(config_path)
    dropout = cfg["multilabel"]["dropout"]
    classes = cfg["global_classes"]["classes"]
    
    # Categories are quality issues only (no 'valid')
    categories = [cls for cls in classes if cls != 'valid']
    
    # Setup model - use full classes for loading checkpoint, then filter outputs
    model, device = initialize_shared_dual_stream_model(dropout, len(classes))
    checkpoint_path = args.checkpoint or cfg["multilabel"]["ckpt_path"]
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    hdf5_path = args.hdf5 or cfg["global_paths"]["bioscan5m_hdf5_path"]

    output_dir = os.path.expanduser(args.output)
    os.makedirs(output_dir, exist_ok=True)

    inference_csv = os.path.join(output_dir, "image_probabilities.csv")
    if os.path.exists(inference_csv):
            os.remove(inference_csv)

    print("Getting multilabel probabilities for all images...")
    print(f"Categories: {categories}")
    print(f"Using HDF5: {hdf5_path}")
    print(f"Using checkpoint: {checkpoint_path}")
    if args.split is not None: print(f"Using split: {args.split}")
    print("-" * 40)

    count = 0
    with open(inference_csv, "w", newline="") as inference_output:
        writer = csv.writer(inference_output)
        header = ["id"] + [f"{cat}_probability" for cat in categories]
        writer.writerow(header)

        count = get_hdf5_probabilities(
            model=model,
            device=device,
            classes=classes,
            writer=writer,
            hdf5_path=hdf5_path,
            split=args.split,
        )

    print(f"\nProbabilities saved to: {inference_csv}")
    print(f"Total images processed: {count}")
