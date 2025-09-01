import os
import csv
import shutil
import torch
from PIL import Image
from bioscan_imgfilter.data_processing.dataloaders import get_transforms
from bioscan_imgfilter.models.train_helper_functions import (
    compute_metrics,
    initialize_multi_class_label_model,
    open_config,
)




# CSV + Folder Setup
def create_csvs(output_dir):
    csv_writers = {}
    for cls in categories:
        class_dir = os.path.join(output_dir, cls)
        os.makedirs(class_dir, exist_ok=True)
        csv_path = os.path.join(class_dir, f"{cls}.txt")
        f = open(csv_path, mode="w", newline="")
        writer = csv.writer(f)
        csv_writers[cls] = writer
    return csv_writers


def classify_images_and_write_csv(csv_file, output_dir, confidence_threshold=0.0):

    os.makedirs(output_dir, exist_ok=True)

    csv_writers = create_csvs(output_dir)

    # Read image paths from CSV file
    with open(csv_file, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            img_path = row[0]
            if not os.path.isfile(img_path):
                print(f"Skipping missing file: {img_path}")
                continue

            filename = os.path.basename(img_path)
            name_only = os.path.splitext(filename)[0]

            image = Image.open(img_path).convert("RGB")
            input_tensor = inference_transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(input_tensor)
                probs = torch.softmax(logits, dim=1)
                predicted_label = torch.argmax(probs).item()
                confidence = probs[0][predicted_label].item()

            if confidence < confidence_threshold:
                continue

            class_name = categories[predicted_label]
            dest_path = os.path.join(output_dir, class_name, filename)
            shutil.copy(img_path, dest_path)
            csv_writers[class_name].writerow([name_only])
            print(f"{filename} -> {class_name} (Conf: {confidence:.2f})")


# Run
if __name__ == "__main__":

    # Setup configuration
    config_path = "config.yaml"
    cfg = open_config(config_path)

    output_dir = "dataset/output"

    csv_file = cfg["test_classes"]["test_anns"]
    dropout = cfg["multiclass"]["dropout"]
    n_classes = cfg["global_classes"]["n_classes"]
    classes = cfg["global_classes"]["classes"]
    categories = cfg["global_classes"]["classes"]
    lr = cfg["multiclass"]["learning_rate"]
    weight_decay = cfg["multiclass"]["weight_decay"]

    # Setup model
    model, device = initialize_multi_class_label_model(dropout, n_classes)
    checkpoint = torch.load(cfg["multiclass"]["ckpt_path"], map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Transforms
    _, inference_transform = get_transforms()

    classify_images_and_write_csv(csv_file, output_dir, confidence_threshold=0.0)

    # Delete the initial test image csv file (optional)
    # os.remove(csv_file)
