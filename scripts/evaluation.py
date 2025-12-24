# import os
# import csv
# import torch
# from PIL import Image
# from bioscan_imgquality.data_processing.dataloaders import get_transforms
# from bioscan_imgquality.models.train_helper_functions import (
#     compute_metrics,
#     initialize_dual_stream_model,
#     initialize_shared_dual_stream_model,
#     initialize_multi_class_label_model,
#     open_config,
# )


# def evaluation(csv_file, model, ckpt, confidence_threshold=0.0):

#      # Load cached paths
#     with open(uncropped_cache_file, "rb") as f:
#         uncropped_cache = pickle.load(f)
#     with open(cropped_cache_file, "rb") as f:
#         cropped_cache = pickle.load(f)


#     model.load_state_dict(ckpt["model_state_dict"])
#     model.eval()
#     all_predictions = []
#     all_true = []

#     with open(csv_file, "r") as f:
#         reader = csv.reader(f)
#         for row in reader:
#             img_path = row[0].strip()
#             row_labels = row[1:]  # label values as strings "0"/"1"

#             if not os.path.isfile(img_path):
#                 print(f"Skipping missing file: {img_path}")
#                 continue

#             image = Image.open(img_path).convert("RGB")
#             _, inference_transform = get_transforms()
#             input_tensor = inference_transform(image).unsqueeze(0).to(device)

#             with torch.no_grad():
#                 logits = model(input_tensor)
#                 probs = torch.softmax(logits, dim=1)
#                 predicted_label = torch.argmax(probs).item()
#                 confidence = probs[0][predicted_label].item()

#             if confidence < confidence_threshold:
#                 continue

#             true_label = None
#             for i, val in enumerate(row_labels):
#                 if val.strip() == "1":
#                     true_label = i
#                     break

#             if true_label is None:
#                 print(f"No true label found for {img_path}")
#                 continue

#             all_true.append(true_label)
#             all_predictions.append(predicted_label)

#     val_conf_matrix, val_class_report = compute_metrics(
#         all_true, all_predictions, classes, target_cls=None, mode="multilabel"
#     )

#     return val_class_report, val_conf_matrix


# # Run
# if __name__ == "__main__":
#     config_path = "config.yaml"
#     cfg = open_config(config_path)

#     dropout = cfg["multilabel"]["dropout"]
#     classes = cfg["global_classes"]["classes"]
#     classes = cfg["global_classes"]["classes"]
#     categories = cfg["global_classes"]["classes"]
#     lr = cfg["multilabel"]["learning_rate"]
#     weight_decay = cfg["multilabel"]["weight_decay"]
#     verified_sample_anns = cfg["sample_classes"]["sample_anns"]

    

#     # Setup model
#     model, device = initialize_shared_dual_stream_model(dropout, len(classes))
#     ckpt = torch.load(cfg["multilabel"]["ckpt_path"], map_location=device)

#     # Run evaluation
#     val_class_report, val_conf_matrix = evaluation(
#         verified_sample_anns, model, ckpt, confidence_threshold=0.0
#     )
#     print(val_class_report)
#     print(val_conf_matrix)
import os
import pickle
import torch
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, multilabel_confusion_matrix
from bioscan_imgquality.data_processing.dataloaders import get_transforms
from bioscan_imgquality.models.train_helper_functions import (
    initialize_shared_dual_stream_model,
    initialize_multi_class_label_model,
    open_config,
)


def evaluate_model(
    model,
    device,
    gt_csv_path,
    uncropped_cache_file,
    cropped_cache_file,
    categories,
    threshold=0.5,
    print_confusion=False,
):
    """Runs evaluation and prints metrics."""

    # --- Load caches ---
    with open(uncropped_cache_file, "rb") as f:
        uncropped_cache = pickle.load(f)
    with open(cropped_cache_file, "rb") as f:
        cropped_cache = pickle.load(f)

    # --- Load GT ---
    df = pd.read_csv(gt_csv_path)
    ids = df["id"].tolist()
    y_true = df[categories].values.astype(int)

    # --- Transforms ---
    _, inference_transform = get_transforms()

    y_pred = []

    for img_id in ids:
        uncropped_path = uncropped_cache.get(img_id)
        cropped_path = cropped_cache.get(img_id)

        if not uncropped_path or not cropped_path:
            print(f"⚠️ Skipping missing path for {img_id}")
            y_pred.append([0] * len(categories))
            continue

        # Load and preprocess
        uncropped_img = Image.open(uncropped_path).convert("RGB")
        cropped_img = Image.open(cropped_path).convert("RGB")

        uncropped_tensor = inference_transform(uncropped_img).unsqueeze(0).to(device)
        cropped_tensor = inference_transform(cropped_img).unsqueeze(0).to(device)

        # Inference
        with torch.no_grad():
            # logits = model(uncropped_tensor, cropped_tensor) # shared backbone (cropped + uncropped)
            logits = model(uncropped_tensor) # uncropped only

            probs = torch.sigmoid(logits)[0].cpu().numpy()

        preds = (probs >= threshold).astype(int).tolist()
        y_pred.append(preds)

    y_pred = np.array(y_pred)

    # --- Ensure shapes match ---
    if y_pred.shape[1] != y_true.shape[1]:
        diff = y_true.shape[1] - y_pred.shape[1]
        if diff > 0:
            y_pred = np.hstack([y_pred, np.zeros((y_pred.shape[0], diff), dtype=int)])
        else:
            y_pred = y_pred[:, :y_true.shape[1]]

     # ===== NEW SECTION: Print TP and FN for 'frag' =====
    if "frag" in categories:
        frag_idx = categories.index("frag")

        frag_true = y_true[:, frag_idx]
        frag_pred = y_pred[:, frag_idx]

        # TP: label=1 and predicted=1
        tp_ids = [ids[i] for i in range(len(ids)) if frag_true[i] == 1 and frag_pred[i] == 1]

        # FN: label=1 but predicted=0
        fn_ids = [ids[i] for i in range(len(ids)) if frag_true[i] == 1 and frag_pred[i] == 0]

        print("\n===== 'frag' True Positives (TP) =====")
        for x in tp_ids:
            print(x)

        print("\n===== 'frag' False Negatives (FN) =====")
        for x in fn_ids:
            print(x)
    else:
        print("⚠️ 'frag' not found in categories list.\n")

    # --- Metrics ---
    print("\n===== Classification Report =====")
    print(classification_report(y_true, y_pred, target_names=categories))

    # Optional confusion matrices
    if print_confusion:
        print("\n===== Confusion Matrices =====")
        cm = multilabel_confusion_matrix(y_true, y_pred)
        for i, cat in enumerate(categories):
            tn, fp, fn, tp = cm[i].ravel()
            print(f"{cat}: TP={tp}, FP={fp}, FN={fn}, TN={tn}")

    return y_true, y_pred


if __name__ == "__main__":

    # --- Load config and model ---
    config_path = "config.yaml"
    cfg = open_config(config_path)

    uncropped_pckl_file_pth = 'dataset/BIOSCAN_5M_original_256/bioscan5m/images/original_256/path_cache.pkl'
    cropped_pckl_file_pth = 'dataset/BIOSCAN_5M_cropped_256/bioscan5m/images/cropped_256/path_cache.pkl'
    gt_csv_path = "val_annotations.csv"  # your provided CSV

    dropout = cfg["multilabel"]["dropout"]
    classes = cfg["global_classes"]["classes"]

    # skip 'valid' column
    # categories = [cls for cls in classes if cls != 'valid']

    ckpt_1k = "checkpoints/6k_n_best_multilabel_checkpoint.pth"

    # Load model
    model, device = initialize_multi_class_label_model(dropout, len(classes))
    # checkpoint = torch.load(cfg["multilabel"]["ckpt_path"], map_location=device)

    checkpoint = torch.load(ckpt_1k, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Evaluate
    evaluate_model(
        model,
        device,
        gt_csv_path,
        uncropped_pckl_file_pth,
        cropped_pckl_file_pth,
        classes,
        threshold=0.5,        # usually 0.5 for sigmoid outputs
        print_confusion=True  # optional
    )
