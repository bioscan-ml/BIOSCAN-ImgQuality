"""Audit one annotation label against zero-shot CLIP predictions.

Example:
  python -m scripts.clip_label_audit --hdf5 /project/3dlg-hcvc/bioscan_img_quality/BIOSCAN_5M.hdf5 \
    --annotations model_iterations/03/annotations_post.csv --label empty \
    --split all --image-view original --output clip_audit/empty_original_all
"""

import argparse
import csv
import json
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

import clip
from bioscan_imgquality.data_processing.dataloaders import HDF5InferenceDataset


LABEL_PROMPTS = {
    "empty": (["an empty image", "no biological specimen visible"],
               ["an image containing a biological specimen", "an insect specimen visible"]),
    "plant": (["a plant", "green vegetation", "leaves visible"],
               ["no plant or vegetation", "an insect with no plant visible"]),
}
TEMPLATES = ["{}", "a photo of {}", "a photograph showing {}", "a biological specimen image showing {}"]


def text_embedding(model, texts, device):
    with torch.inference_mode():
        tokens = clip.tokenize(texts).to(device)
        features = model.encode_text(tokens).float()
        features /= features.norm(dim=-1, keepdim=True)
        features = features.mean(dim=0)
        return features / features.norm()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--label", default="empty", choices=sorted(LABEL_PROMPTS))
    p.add_argument("--split", default="all", choices=["all", "train", "val", "test", "unassigned"])
    p.add_argument("--image-view", choices=["original", "cropped"], default="original")
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="ViT-B/32")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(args.model, device=device)
    model.eval()

    positive, negative = LABEL_PROMPTS[args.label]
    positive = text_embedding(model, [t.format(x) for x in positive for t in TEMPLATES], device)
    negative = text_embedding(model, [t.format(x) for x in negative for t in TEMPLATES], device)
    text_features = torch.stack([positive, negative])

    split = None if args.split == "all" else args.split
    dataset = HDF5InferenceDataset(args.hdf5, split=split, transform=preprocess)
    annotations = pd.read_csv(args.annotations)
    if "id" not in annotations or args.label not in annotations:
        raise ValueError(f"Annotations must contain 'id' and '{args.label}' columns")
    annotations["id"] = annotations["id"].astype(str)
    annotation_map = annotations.set_index("id")[args.label].to_dict()

    # Auditing does not require running CLIP over millions of unannotated
    # images. Restrict the dataset to IDs present in the annotation file.
    annotated_ids = set(annotation_map)
    annotated_array = np.asarray(list(annotated_ids), dtype=str)
    candidate_ids = np.asarray(dataset.pids[dataset.valid_indices], dtype=str)
    matches = np.isin(candidate_ids, annotated_array)
    dataset.valid_indices = dataset.valid_indices[matches]
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device == "cuda"),
    )
    print(f"Auditing {len(dataset)} annotated images (device: {device})")

    rows = []
    with torch.inference_mode():
        for original, cropped, ids in tqdm(loader, total=len(loader), desc="CLIP audit"):
            images = original if args.image_view == "original" else cropped
            image_features = model.encode_image(
                images.to(device, non_blocking=True)
            ).float()
            image_features /= image_features.norm(dim=-1, keepdim=True)
            logits = 100 * image_features @ text_features.T
            probs = logits.softmax(dim=1)[:, 0].cpu().tolist()
            for pid, prob in zip(ids, probs):
                annotation = annotation_map.get(str(pid), -1)
                prediction = int(prob >= 0.5)
                rows.append({
                    "id": str(pid), "annotation": annotation,
                    "clip_probability_positive": prob, "clip_prediction": prediction,
                    "agreement": annotation in (0, 1) and prediction == int(annotation),
                    "confidence": abs(prob - 0.5) * 2,
                })

    predictions = pd.DataFrame(rows)
    predictions.to_csv(out / "predictions_for_review.csv", index=False)
    labelled = predictions[predictions.annotation.isin([0, 1])].copy()
    if labelled.empty:
        raise ValueError("No annotation IDs matched the HDF5 IDs with a 0/1 label")
    y_true, y_pred = labelled.annotation.astype(int), labelled.clip_prediction.astype(int)
    metrics = {
        "label": args.label, "image_view": args.image_view, "split": args.split,
        "n_hdf5_images": len(predictions), "n_matched_labelled": len(labelled),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix_rows_true_0_1": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    labelled[labelled.clip_prediction != labelled.annotation].sort_values("confidence").to_csv(
        out / "disagreements_for_review.csv", index=False
    )
    print(json.dumps(metrics, indent=2))
    print(f"Review files written to {out}")


if __name__ == "__main__":
    main()
