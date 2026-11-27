"""Zero-shot CLIP classification for BIOSCAN HDF5 images.

Example:
  python -m scripts.clip_zero_shot --hdf5 dataset/cropped_uncropped_6k_images.hdf5 \
      --split test --output clip_predictions.csv

Each task is a pair of competing labels.  Prompt templates are averaged before
classification (prompt ensembling), which is usually more stable than relying
on one phrase.  This is a classifier for exploration/auditing, not a trained
replacement for the project quality model.
"""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    import clip
except ImportError as exc:
    raise ImportError(
        "Install OpenAI CLIP first: pip install git+https://github.com/openai/CLIP.git"
    ) from exc

from bioscan_imgquality.data_processing.dataloaders import HDF5InferenceDataset


DEFAULT_TASKS = {
    "plant": {
        "positive": [
            "a plant",
            "green vegetation",
            "leaves",
            "a botanical specimen",
        ],
        "negative": [
            "no plant",
            "no vegetation",
            "no botanical specimen",
        ],
    },
    "bad_colour_balance": {
        "positive": [
            "unnatural colour cast",
            "incorrect white balance",
            "severe colour imbalance",
            "unnatural yellow, pink, or other colour tint",
        ],
        "negative": [
            "natural colours",
            "correct white balance",
            "no obvious colour cast",
        ],
    },
}

DEFAULT_TEMPLATES = [
    "{}",
    "a photo of {}",
    "a petri dish showing {}",
    "a well showing {}",
]


def encode_class_prompts(model, tokenizer, labels, templates, device):
    """Return one normalized text embedding per class after prompt ensembling."""
    class_embeddings = []
    with torch.no_grad():
        for label in labels:
            prompts = [template.format(label) for template in templates]
            tokens = tokenizer(prompts).to(device)
            embeddings = model.encode_text(tokens).float()
            embeddings /= embeddings.norm(dim=-1, keepdim=True)
            embedding = embeddings.mean(dim=0)
            embedding /= embedding.norm()
            class_embeddings.append(embedding)
    return torch.stack(class_embeddings)


def parse_tasks(values):
    tasks = dict(DEFAULT_TASKS)
    for value in values or []:
        name, positive, negative = value.split("=", 1)[0], *value.split("=", 1)[1].split("|", 1)
        tasks[name] = [positive, negative]
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", required=True)
    parser.add_argument("--split", default=None, choices=["train", "val", "test", "unassigned"])
    parser.add_argument("--output", default="classified_output/clip_predictions.csv")
    parser.add_argument("--model", default="ViT-B/32", help="OpenAI CLIP model name")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--task", action="append", metavar="NAME=POSITIVE|NEGATIVE",
        help="Add/replace a binary task; may be supplied repeatedly",
    )
    parser.add_argument(
        "--template", action="append",
        help="Prompt template containing {}; may be supplied repeatedly",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(args.model, device=device)
    model.eval()
    tasks = parse_tasks(args.task)
    templates = args.template or DEFAULT_TEMPLATES

    text_features = {
        name: encode_class_prompts(model, clip.tokenize, labels, templates, device)
        for name, labels in tasks.items()
    }

    dataset = HDF5InferenceDataset(args.hdf5, split=args.split, transform=preprocess)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["id"] + [f"{name}_positive_probability" for name in tasks]
    fieldnames += [f"{name}_prediction" for name in tasks]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        with torch.inference_mode():
            for uncropped, _cropped, ids in loader:
                image_features = model.encode_image(uncropped.to(device)).float()
                image_features /= image_features.norm(dim=-1, keepdim=True)
                for row_idx, pid in enumerate(ids):
                    row = {"id": pid}
                    for name, features in text_features.items():
                        # CLIP's learned logit scale is useful for ranking but
                        # the paired softmax makes the output easy to interpret.
                        logits = 100 * image_features[row_idx] @ features.T
                        probabilities = logits.softmax(dim=0)
                        row[f"{name}_positive_probability"] = f"{probabilities[0].item():.6f}"
                        row[f"{name}_prediction"] = "positive" if probabilities[0] >= probabilities[1] else "negative"
                    writer.writerow(row)
    print(f"Wrote {len(dataset)} predictions to {output}")
    print(f"Tasks: {', '.join(tasks)} | device: {device} | templates: {len(templates)}")


if __name__ == "__main__":
    main()
