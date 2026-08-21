import torch
import numpy as np
import pandas as pd
import argparse
from bioscan_imgquality.data_processing.dataloaders import (
    get_test_loader,
    get_multilabel_test_dataset,
)
from bioscan_imgquality.models.train_helper_functions import (
    initialize_shared_dual_stream_model,
    open_config,
    compute_metrics,
)


def evaluate_model(
    model,
    device,
    test_loader,
    categories,
    threshold=0.5,
    print_confusion=True,
    dual_stream=True,
    label_indices=None,
    id_filter=None,
):
    """Runs evaluation on the test set and prints metrics.

    label_indices: if provided, restricts BOTH predictions and labels to
        these column indices (e.g. to score a model only on the class
        subset another model was trained on).
    id_filter: if provided, restricts scoring to samples whose id appears
        in id_filter (e.g. to score on another model's original split).
    """

    ids, y_true, y_pred = [], [], []
    for original_img, cropped_img, labels, pid in test_loader:
        original_tensor = original_img.to(device)

        with torch.no_grad():
            if dual_stream:
                cropped_tensor = cropped_img.to(device)
                logits = model(original_tensor, cropped_tensor)
            else:
                logits = model(original_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()

        preds = (probs >= threshold).astype(int)
        labels_np = labels.numpy().astype(int)

        # Restrict BOTH predictions and labels to the same class subset,
        # so we're not scoring against classes the model never predicted.
        if label_indices is not None:
            preds = preds[:, label_indices]
            labels_np = labels_np[:, label_indices]

        for i, sample_id in enumerate(pid):
            sid = sample_id.item() if hasattr(sample_id, "item") else sample_id
            sid = str(sid)
            if id_filter is not None and sid not in id_filter:
                continue
            ids.append(sid)
            y_true.append(labels_np[i])
            y_pred.append(preds[i])

    if id_filter is not None:
        print(
            f"Evaluated {len(ids)} / {len(id_filter)} requested samples from id_filter "
            f"(some ids may be missing from this test_loader)."
        )

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    conf_matrix, class_report = compute_metrics(y_true, y_pred, categories, mode="multilabel", output_dict=True)

    print("\n===== Classification Report =====")
    print(class_report)

    if print_confusion:
        print("\n===== Confusion Matrices =====")
        for i, cat in enumerate(categories):
            tn, fp, fn, tp = conf_matrix[i].ravel()
            print(f"{cat}: TP={tp}, FP={fp}, FN={fn}, TN={tn}")

    return ids, y_true, y_pred, conf_matrix, class_report


def load_model1_test_ids(csv_path, id_col="id", split_col="split", split_value="test"):
    """
    Reads Model 1's original annotations/splits CSV and returns the set of
    sample IDs assigned to its test split.
    """
    df = pd.read_csv(csv_path)
    test_ids = set(df.loc[df[split_col] == split_value, id_col].astype(str))
    return test_ids


if __name__ == "__main__":

    # --- Load config ---
    config_path = "config.yaml"
    cfg = open_config(config_path)

    dropout = cfg["multilabel"]["dropout"]
    classes = cfg["global_classes"]["classes"]

    # Assumes current model checkpoint is saved at dataset/checkpoints/best_multilabel_checkpoint.pth
    ckpt_path_curr = cfg["multilabel"]["ckpt_path"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--prev_checkpoint", required=True, help="Path to previously trained model checkpoint")
    parser.add_argument("--test_set", required=True, help="Path to test set to score")
    args = parser.parse_args()

    hdf5_path = cfg["global_paths"]["hdf5_path"]
    test_anns_pth = args.test_set

    batch_size = cfg["global_finetuning_settings"]["batch_size"]

    test_data = get_multilabel_test_dataset(test_anns_pth, hdf5_path=hdf5_path)
    test_loader = get_test_loader(test_data, batch_size=batch_size)

    # --- Evaluating the current model ---
    model, device = initialize_shared_dual_stream_model(dropout, len(classes))
    ckpt = torch.load(ckpt_path_curr, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"\n=== Current model, evaluated on {test_anns_pth} ===")
    evaluate_model(
        model,
        device,
        test_loader,
        classes,
        threshold=0.5,
        print_confusion=True,
        dual_stream=True,
    )

    # --- Evaluating the previous model ---
    model2, device = initialize_shared_dual_stream_model(dropout, len(classes))
    model2_ckpt_path = args.prev_checkpoint
    model2_ckpt = torch.load(model2_ckpt_path, map_location=device)
    model2.load_state_dict(model2_ckpt["model_state_dict"])
    model2.eval()

    print(f"\n=== Previous model, evaluated on {test_anns_pth} ===")
    evaluate_model(
        model2,
        device,
        test_loader,
        classes,
        threshold=0.5,
        print_confusion=True,
        dual_stream=True,
    )