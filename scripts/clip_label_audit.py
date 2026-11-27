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

    "bad_colour_balance": {
        "positive": [
            "unnatural yellow colour cast",
            "faint pastel pink or yellow tint washing over the image"        ],
        "negative": [
            "white-balanced biological specimen photograph",
            "an insect's natural pigmentation, not incorrect white balance"
        ],
    },

    "corrupted": {
        "positive": [
            "visibly corrupted and unusable biological specimen image with severe digital damage",
            "horizontal scanlines, broken bands, or distorted rows of pixels obscuring the image",
            "partially decoded image with missing, duplicated, or greyed-out regions",
            "biological specimen image with severe block noise or transmission artifacts that destroy image details",
        ],
        "negative": [
            "clear, intact biological specimen photograph",
            "correctly rendered image with continuous details and no digital distortion",
            "image with a global yellow, pink, blue, or green colour cast but no structural damage",
            "bad white balance or colour balance in an otherwise intact image",
            "normal clear petri dish or glass container photographed from above",
            "transparent liquid, circular reflections, glare, bubbles, or bright rings in an intact image",
            "a small biological specimen in an intact low-contrast image",
            "image with natural colour variation, reflections, glare, or low contrast but no corruption",
        ],
    },

    "bad_lighting": {
        "positive": [
            "low light images",
            "Low-contrast images"
        ],
        "negative": [
            "well-exposed photograph",
            "bright, pale, washed-out, or overexposed image"        ],
    },

    "multi_insect": {
        "positive": [
            "two or more distinct insects visible in the same photograph",
            "multiple separate insect bodies in one image, each with its own head and body",
            "two or more identifiable insect specimens in the same container",
            "a photograph containing several separate insect individuals",
            "an insect and a clearly detached wing, leg, or body fragment in the same image",
        ],
        "negative": [
            "singular object in the image",
            "empty dish with no insect or insect fragment visible"
        ],
    },

    "empty": {
        "positive": [
            "an unoccupied ringed well with only dish reflections visible",
            "an empty circular well",
            "a petri dish containing only its background surface",
            "an unoccupied petri dish",
            "an empty dish showing only the background",
        ],
        "negative": [
            "an insect visible in a petri dish",
            "a tiny pale or translucent insect specimen in a well",
            "a visible insect with a recognizable body, legs, wings, or antennae",
            "a clearly visible detached insect body part or fragment in the dish",
            "a small insect larva or worm-like specimen in a dish"        
        ],
    },

    "larvae": {
        "positive": [
            "insect larva that is clearly soft-bodied and worm-like",
            "small worm-like immature insect with no wings or developed legs",
            "immature insect larva whose body is soft and not adult-like",
            "an elongated, segmented, tapered soft-bodied insect larva",
            "a larva with a small head and tiny undeveloped appendages but no functional wings",
        ],
        "negative": [
            "adult insect with legs, antennae, or large compound eyes",
            "detached insect body fragment, leg, or wing",
            "a single detached leg, antenna, hair, or other thin appendage",
        ],
    },

    "frag": {
        "positive": [
            "only part of an insect is visible because the rest extends beyond the edge of the photograph",
            "a severely clipped object with most of the object outside the image",
            "an object photographed too close to the edge so that part of the object is missing from the frame",
        ],
        "negative": [
            "an object fully visible inside the frame and not touching the image boundary",
            "a fully visible object photographed with clear margins on every side",
        ],
    },

    "body_part": {
        "positive": [
            "a detached insect leg photographed by itself",
            "a detached insect wing with no complete insect visible",
            "an isolated insect antenna or appendage with no whole insect present",
            "a separated insect head, thorax, abdomen, leg, or wing",
            "only a detached part of an insect is visible in the dish",
            "an insect appendage lying separately from the rest of the insect",
        ],
        "negative": [
            "a complete intact insect with its head, body, legs, and wings attached",
            "a complete insect with all major body parts connected",
            "an insect specimen whose legs, wings, and antennae are attached to its body",
        ],
    },


    "blurry": {
        "positive": [
            "small blur in image",
            "indistinct blob with no sharp details",
        ],
        "negative": [
            "a sharply focused insect with distinct legs, wings, and body features",
            "a sharp in-focus photograph of an insect with crisp edges",
            "a clear image with well-defined details and no blur"
        ],
    },

    "plant": {
        "positive": ["a plant", "green vegetation", "leaves visible"],
        "negative": ["no plant or vegetation", "an insect with no plant visible"],
    },
}
TEMPLATES = [
    "{}",
    "a photo of {}",
    "a photograph including {}",
    "a petri dish showing {}",
    "a biological specimen image showing {}"
    ]


def text_embedding(model, texts, device):
    with torch.inference_mode():
        tokens = clip.tokenize(texts).to(device)
        features = model.encode_text(tokens).float()
        features /= features.norm(dim=-1, keepdim=True)
        return features


def mean_text_feature(features):
    feature = features if features.ndim == 1 else features.mean(dim=0)
    return feature / feature.norm()


def binary_probability(image_features, positive_features, negative_features):
    pair_features = torch.stack([positive_features, negative_features])
    logits = 100 * image_features @ pair_features.T
    return logits.softmax(dim=1)[:, 0]


def multi_view_probability(image_features, positive_features, negative_features):
    probabilities = [
        binary_probability(features, positive_features, negative_features)
        for features in image_features
    ]
    return torch.stack(probabilities).mean(dim=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--label", default="empty", choices=sorted(LABEL_PROMPTS))
    p.add_argument("--split", default="all", choices=["all", "train", "val", "test", "unassigned"])
    p.add_argument("--image-view", choices=["original", "cropped", "both"], default="original")
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="ViT-B/32")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0.613)
    args = p.parse_args()

    if not 0 <= args.threshold <= 1:
        p.error("--threshold must be between 0 and 1")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(args.model, device=device)
    model.eval()

    prompt_texts = LABEL_PROMPTS[args.label]
    positive_prompts = prompt_texts["positive"]
    negative_prompts = prompt_texts["negative"]
    positive_features = torch.stack([
        mean_text_feature(text_embedding(
            model, [t.format(prompt) for t in TEMPLATES], device
        ))
        for prompt in positive_prompts
    ])
    negative_features = torch.stack([
        mean_text_feature(text_embedding(
            model, [t.format(prompt) for t in TEMPLATES], device
        ))
        for prompt in negative_prompts
    ])
    positive_mean = mean_text_feature(positive_features)
    negative_mean = mean_text_feature(negative_features)
    positive_sum = positive_features.sum(dim=0)
    negative_sum = negative_features.sum(dim=0)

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
    influence_values = {
        **{f"positive_{i}": [] for i in range(len(positive_prompts))},
        **{f"negative_{i}": [] for i in range(len(negative_prompts))},
    }
    with torch.inference_mode():
        for original, cropped, ids in tqdm(loader, total=len(loader), desc="CLIP audit"):
            if args.image_view == "both":
                view_images = (original, cropped)
            elif args.image_view == "original":
                view_images = (original,)
            else:
                view_images = (cropped,)

            image_features = []
            for images in view_images:
                features = model.encode_image(
                    images.to(device, non_blocking=True)
                ).float()
                features /= features.norm(dim=-1, keepdim=True)
                image_features.append(features)

            probs = multi_view_probability(
                image_features, positive_mean, negative_mean
            )
            batch_influences = {}
            for i in range(len(positive_prompts)):
                loo_positive = positive_mean if len(positive_prompts) == 1 else mean_text_feature(
                    (positive_sum - positive_features[i]) / (len(positive_prompts) - 1)
                )
                batch_influences[f"positive_{i}"] = (
                    probs - multi_view_probability(image_features, loo_positive, negative_mean)
                ).cpu().tolist()
            for i in range(len(negative_prompts)):
                loo_negative = negative_mean if len(negative_prompts) == 1 else mean_text_feature(
                    (negative_sum - negative_features[i]) / (len(negative_prompts) - 1)
                )
                batch_influences[f"negative_{i}"] = (
                    probs - multi_view_probability(image_features, positive_mean, loo_negative)
                ).cpu().tolist()

            for row_index, (pid, prob) in enumerate(zip(ids, probs.cpu().tolist())):
                row_influences = {}
                for key, values in batch_influences.items():
                    value = values[row_index]
                    influence_values[key].append(value)
                    row_influences[key] = value
                annotation = annotation_map.get(str(pid), -1)
                prediction = int(prob >= args.threshold)
                rows.append({
                    "id": str(pid), "annotation": annotation,
                    "clip_probability_positive": prob, "clip_prediction": prediction,
                    "agreement": annotation in (0, 1) and prediction == int(annotation),
                    "confidence": abs(prob - args.threshold) * 2,
                    "prompt_influence_json": json.dumps(row_influences, sort_keys=True),
                })

    predictions = pd.DataFrame(rows)
    predictions.to_csv(out / "predictions_for_review.csv", index=False)

    diagnostics = []
    for role, prompts in (("positive", positive_prompts), ("negative", negative_prompts)):
        for i, prompt in enumerate(prompts):
            values = np.asarray(influence_values[f"{role}_{i}"], dtype=float)
            diagnostics.append({
                "role": role,
                "prompt_index": i,
                "prompt": prompt,
                "mean_influence": float(values.mean()),
                "mean_absolute_influence": float(np.abs(values).mean()),
                "std_influence": float(values.std()),
            })
    pd.DataFrame(diagnostics).sort_values(
        "mean_absolute_influence", ascending=False
    ).to_csv(out / "prompt_diagnostics.csv", index=False)
    labelled = predictions[predictions.annotation.isin([0, 1])].copy()
    if labelled.empty:
        raise ValueError("No annotation IDs matched the HDF5 IDs with a 0/1 label")
    y_true, y_pred = labelled.annotation.astype(int), labelled.clip_prediction.astype(int)
    metrics = {
        "label": args.label, "image_view": args.image_view, "split": args.split,
        "threshold": args.threshold,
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
