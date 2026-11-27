"""Rank CLIP prompts by separation of a binary ground-truth label."""

import argparse
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from bioscan_imgquality.data_processing.dataloaders import HDF5InferenceDataset
from scripts.clip_label_audit import LABEL_PROMPTS, TEMPLATES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--label", default="bad_colour_balance", choices=sorted(LABEL_PROMPTS))
    parser.add_argument("--image-view", default="original", choices=["original", "cropped"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    annotations = pd.read_csv(args.annotations)
    annotations["id"] = annotations["id"].astype(str)
    annotation_map = annotations.set_index("id")[args.label].to_dict()

    dataset = HDF5InferenceDataset(args.hdf5, split=args.split, transform=preprocess)
    candidate_ids = np.asarray(dataset.pids[dataset.valid_indices], dtype=str)
    keep = np.isin(candidate_ids, np.asarray(list(annotation_map), dtype=str))
    dataset.valid_indices = dataset.valid_indices[keep]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    image_features = []
    image_ids = []
    with torch.inference_mode():
        for original, cropped, ids in tqdm(loader, desc="image features"):
            images = original if args.image_view == "original" else cropped
            features = model.encode_image(images.to(device)).float()
            features /= features.norm(dim=-1, keepdim=True)
            image_features.append(features)
            image_ids.extend(str(pid) for pid in ids)
    image_features = torch.cat(image_features)
    labels = np.asarray([int(annotation_map[pid]) for pid in image_ids])

    rows = []
    with torch.inference_mode():
        for role in ("positive", "negative"):
            for prompt in LABEL_PROMPTS[args.label][role]:
                texts = [template.format(prompt) for template in TEMPLATES]
                text_features = model.encode_text(clip.tokenize(texts).to(device)).float()
                text_features /= text_features.norm(dim=-1, keepdim=True)
                text_feature = text_features.mean(dim=0)
                text_feature /= text_feature.norm()
                similarities = (image_features @ text_feature).cpu().numpy()
                positive_mean = similarities[labels == 1].mean()
                negative_mean = similarities[labels == 0].mean()
                if role == "positive":
                    separation = positive_mean - negative_mean
                    auc = roc_auc_score(labels, similarities)
                else:
                    separation = negative_mean - positive_mean
                    auc = roc_auc_score(labels, -similarities)
                rows.append({
                    "role": role,
                    "prompt": prompt,
                    "n_ground_truth_positive": int((labels == 1).sum()),
                    "n_ground_truth_negative": int((labels == 0).sum()),
                    "mean_similarity_ground_truth_positive": float(positive_mean),
                    "mean_similarity_ground_truth_negative": float(negative_mean),
                    "matching_minus_nonmatching_separation": float(separation),
                    "auc_matching_direction": float(auc),
                })

    result = pd.DataFrame(rows).sort_values(
        ["matching_minus_nonmatching_separation", "auc_matching_direction"],
        ascending=False,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.to_string(index=False))
    print(f"\nWrote {len(result)} prompt rankings to {output}")


if __name__ == "__main__":
    main()
