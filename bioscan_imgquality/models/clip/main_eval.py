"""Evaluate zero-shot CLIP on images with human annotations."""

import json
from collections import defaultdict

import torch
from tqdm import tqdm

from .helper_functions import write_audit, write_prompt_ranking
from .model import encode_prompts, encode_views, score_prompts
from .prompts import LABEL_PROMPTS


class LabelAudit:
    """Accumulate scores for one label using shared image embeddings."""

    def __init__(self, model, device, label, annotations, threshold, rank_prompts):
        self.prompts = LABEL_PROMPTS[label]
        self.prompt_features = {
            role: encode_prompts(model, captions, device)
            for role, captions in self.prompts.items()
        }
        self.annotation_map = annotations
        self.threshold = threshold
        self.rank_prompts = rank_prompts
        self.rows = []
        self.influence_values = defaultdict(list)
        self.scores = defaultdict(list)

    def add_batch(self, views, ids):
        probs, influences = score_prompts(views, self.prompt_features)
        if self.rank_prompts:
            image_features = torch.stack(views).mean(dim=0)
            for role, features in self.prompt_features.items():
                for i, feature in enumerate(features):
                    self.scores[f"{role}_{i}"].extend((image_features @ feature).cpu().tolist())

        for row_index, (pid, prob) in enumerate(zip(ids, probs)):
            row_influences = {}
            for key, values in influences.items():
                value = values[row_index]
                self.influence_values[key].append(value)
                row_influences[key] = value
            annotation = self.annotation_map.get(str(pid), -1)
            prediction = int(prob >= self.threshold)
            self.rows.append({
                "id": str(pid), "annotation": annotation,
                "clip_probability_positive": prob, "clip_prediction": prediction,
                "agreement": annotation in (0, 1) and prediction == int(annotation),
                "confidence": abs(prob - self.threshold) * 2,
                "prompt_influence_json": json.dumps(row_influences, sort_keys=True),
            })


@torch.inference_mode()
def main_eval(model, device, loader, annotation_map, label, image_view, split,
              threshold, output, rank_prompts=False):
    audits = {
        name: LabelAudit(model, device, name, annotations, threshold, rank_prompts)
        for name, annotations in annotation_map.items()
    }
    for original, cropped, ids in tqdm(loader, desc="CLIP audit"):
        views = encode_views(model, original, cropped, image_view, device)
        for audit in audits.values():
            audit.add_batch(views, ids)

    metrics = {}
    for name, audit in audits.items():
        out = output / name if label == "all" else output
        metrics[name] = write_audit(
            audit.rows, audit.prompts, audit.influence_values, out,
            name, image_view, split, threshold,
        )
        if rank_prompts:
            annotations = [row["annotation"] for row in audit.rows]
            write_prompt_ranking(out, audit.prompts, audit.scores, annotations)
    return metrics if label == "all" else metrics[label]
