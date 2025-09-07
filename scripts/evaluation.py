import os
import csv
import torch
from PIL import Image
from bioscan_imgquality.data_processing.dataloaders import get_transforms
from bioscan_imgquality.models.train_helper_functions import (
    compute_metrics,
    initialize_multi_class_label_model,
    open_config,
)


def evaluation(csv_file, model, ckpt, confidence_threshold=0.0):
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    all_predictions = []
    all_true = []

    with open(csv_file, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            img_path = row[0].strip()
            row_labels = row[1:]  # label values as strings "0"/"1"

            if not os.path.isfile(img_path):
                print(f"Skipping missing file: {img_path}")
                continue

            image = Image.open(img_path).convert("RGB")
            _, inference_transform = get_transforms()
            input_tensor = inference_transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(input_tensor)
                probs = torch.softmax(logits, dim=1)
                predicted_label = torch.argmax(probs).item()
                confidence = probs[0][predicted_label].item()

            if confidence < confidence_threshold:
                continue

            true_label = None
            for i, val in enumerate(row_labels):
                if val.strip() == "1":
                    true_label = i
                    break

            if true_label is None:
                print(f"No true label found for {img_path}")
                continue

            all_true.append(true_label)
            all_predictions.append(predicted_label)

    val_conf_matrix, val_class_report = compute_metrics(
        all_true, all_predictions, classes, target_cls=None, mode="multilabel"
    )

    return val_class_report, val_conf_matrix


# Run
if __name__ == "__main__":
    config_path = "config.yaml"
    cfg = open_config(config_path)

    dropout = cfg["multilabel"]["dropout"]
    classes = cfg["global_classes"]["classes"]
    classes = cfg["global_classes"]["classes"]
    categories = cfg["global_classes"]["classes"]
    lr = cfg["multilabel"]["learning_rate"]
    weight_decay = cfg["multilabel"]["weight_decay"]
    verified_sample_anns = cfg["sample_classes"]["sample_anns"]

    # Setup model
    model, device = initialize_multi_class_label_model(dropout, len(classes))
    ckpt = torch.load(cfg["multiclass"]["ckpt_path"], map_location=device)

    # Run evaluation
    val_class_report, val_conf_matrix = evaluation(
        verified_sample_anns, model, ckpt, confidence_threshold=0.0
    )
    print(val_class_report)
    print(val_conf_matrix)
