"""Compute CLIP audit metrics and write review tables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def write_prompt_ranking(out, prompts, scores, annotations):
    labels = np.asarray(annotations)
    valid = np.isin(labels, [0, 1])
    labels = labels[valid]
    if len(np.unique(labels)) < 2:
        raise ValueError("Prompt ranking requires both positive and negative annotations")
    rows = []
    for role, captions in prompts.items():
        for i, prompt in enumerate(captions):
            similarities = np.asarray(scores[f"{role}_{i}"])[valid]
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
    result.to_csv(out / "prompt_ranking.csv", index=False)


def write_audit(rows, prompts, influence_values, output, label, image_view, split, threshold):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame(rows)
    predictions.to_csv(out / "predictions_for_review.csv", index=False)

    diagnostics = []
    for role, captions in prompts.items():
        for i, prompt in enumerate(captions):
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
        "label": label, "image_view": image_view, "split": split,
        "threshold": threshold,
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
    return metrics
