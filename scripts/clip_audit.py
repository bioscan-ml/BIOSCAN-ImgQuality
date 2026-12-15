"""Compare zero-shot CLIP predictions with human annotations."""

import argparse
import json
from pathlib import Path

from bioscan_imgquality.models.clip.prompts import LABEL_PROMPTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hdf5", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--label", default="empty", choices=["all", *sorted(LABEL_PROMPTS)])
    p.add_argument("--split", default="all", choices=["all", "train", "val", "test", "unassigned"])
    p.add_argument("--image-view", choices=["original", "cropped", "both"], default="original")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="ViT-B/32")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0.613)
    p.add_argument("--rank-prompts", action="store_true", help="Also write per-prompt separation and ROC AUC")
    args = p.parse_args()

    if not 0 <= args.threshold <= 1:
        p.error("--threshold must be between 0 and 1")

    from bioscan_imgquality.data_processing.clip_data import get_clip_loader
    from bioscan_imgquality.models.clip.main_eval import main_eval
    from bioscan_imgquality.models.clip.model import load_clip

    labels = list(LABEL_PROMPTS) if args.label == "all" else [args.label]
    model, preprocess, device = load_clip(args.model)
    loader, annotations = get_clip_loader(
        args.hdf5, args.annotations, labels, args.split, preprocess,
        args.batch_size, args.workers, device,
    )
    metrics = main_eval(
        model, device, loader, annotations, args.label, args.image_view,
        args.split, args.threshold, args.output, rank_prompts=args.rank_prompts,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Review files written to {args.output}")


if __name__ == "__main__":
    main()
